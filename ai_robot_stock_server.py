import logging
import os
from typing import Dict, List, Any, Optional

import aiohttp
import pandas as pd
import yfinance as yf
from anthropic import Anthropic
from dotenv import load_dotenv
# FastMCP 라이브러리 사용
from fastmcp import FastMCP

# 환경변수 로드
load_dotenv()

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Anthropic 클라이언트 초기화
anthropic_client = None
try:
    api_key = os.getenv('ANTHROPIC_API_KEY')
    if api_key:
        anthropic_client = Anthropic(api_key=api_key)
        logger.info("Claude API 클라이언트 초기화 완료")
    else:
        logger.warning("ANTHROPIC_API_KEY가 설정되지 않음 - 뉴스 요약 기능 비활성화")
        logger.info("현재 환경변수 확인:")
        # 디버깅용: 환경변수 일부 출력 (보안상 앞 3자리만)
        all_env_keys = [k for k in os.environ.keys() if 'ANTHROPIC' in k]
        logger.info(f"ANTHROPIC 관련 환경변수: {all_env_keys}")
except Exception as e:
    logger.error(f"Claude API 클라이언트 초기화 실패: {e}")
    anthropic_client = None

# AI/로봇 관련 주요 종목들
AI_ROBOT_STOCKS = {
    "NVDA": "NVIDIA Corporation",
    "TSLA": "Tesla Inc",
    "GOOGL": "Alphabet Inc",
    "MSFT": "Microsoft Corporation",
    "PLTR": "Palantir Technologies",
    "ISRG": "Intuitive Surgical",
    "ABBNY": "ABB Ltd ADR",  # ABB의 미국 ADR 심볼로 변경
    "PATH": "UiPath Inc",
    "FANUY": "FANUC Corporation",
    "AAPL": "Apple Inc",
    "AMZN": "Amazon.com Inc",
    "META": "Meta Platforms Inc"
}


class StockAnalyzer:
    def __init__(self):
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    def calculate_technical_indicators(self, df: pd.DataFrame) -> Dict[str, Any]:
        """기술적 지표 계산"""
        try:
            # RSI (Relative Strength Index)
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))

            # MACD (Moving Average Convergence Divergence)
            ema12 = df['Close'].ewm(span=12).mean()
            ema26 = df['Close'].ewm(span=26).mean()
            macd = ema12 - ema26
            signal = macd.ewm(span=9).mean()

            # 이동평균선
            ma20 = df['Close'].rolling(window=20).mean()
            ma50 = df['Close'].rolling(window=50).mean()
            ma200 = df['Close'].rolling(window=200).mean()

            # 볼린저 밴드
            bb_middle = df['Close'].rolling(window=20).mean()
            bb_std = df['Close'].rolling(window=20).std()
            bb_upper = bb_middle + (bb_std * 2)
            bb_lower = bb_middle - (bb_std * 2)

            current_price = df['Close'].iloc[-1]

            return {
                "rsi": float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else None,
                "macd": float(macd.iloc[-1]) if not pd.isna(macd.iloc[-1]) else None,
                "signal": float(signal.iloc[-1]) if not pd.isna(signal.iloc[-1]) else None,
                "ma20": float(ma20.iloc[-1]) if not pd.isna(ma20.iloc[-1]) else None,
                "ma50": float(ma50.iloc[-1]) if not pd.isna(ma50.iloc[-1]) else None,
                "ma200": float(ma200.iloc[-1]) if not pd.isna(ma200.iloc[-1]) else None,
                "bb_upper": float(bb_upper.iloc[-1]) if not pd.isna(bb_upper.iloc[-1]) else None,
                "bb_lower": float(bb_lower.iloc[-1]) if not pd.isna(bb_lower.iloc[-1]) else None,
                "current_price": float(current_price),
                "price_vs_ma20": (current_price / ma20.iloc[-1] - 1) * 100 if not pd.isna(ma20.iloc[-1]) else None,
                "price_vs_ma50": (current_price / ma50.iloc[-1] - 1) * 100 if not pd.isna(ma50.iloc[-1]) else None,
            }
        except Exception as e:
            logger.error(f"기술적 지표 계산 오류: {str(e)}")
            return {}

    def analyze_sentiment(self, indicators: Dict[str, Any]) -> Dict[str, Any]:
        """기술적 지표 기반 매매 신호 분석"""
        signals = []

        # RSI 분석
        if indicators.get('rsi'):
            rsi = indicators['rsi']
            if rsi < 30:
                signals.append("RSI 과매도 구간 (매수 신호)")
            elif rsi > 70:
                signals.append("RSI 과매수 구간 (매도 신호)")
            else:
                signals.append("RSI 중립")

        # MACD 분석
        if indicators.get('macd') and indicators.get('signal'):
            if indicators['macd'] > indicators['signal']:
                signals.append("MACD 골든크로스 (매수 신호)")
            else:
                signals.append("MACD 데드크로스 (매도 신호)")

        # 이동평균선 분석
        if indicators.get('price_vs_ma20') and indicators.get('price_vs_ma50'):
            if indicators['price_vs_ma20'] > 0 and indicators['price_vs_ma50'] > 0:
                signals.append("단기/중기 이평선 상회 (상승 추세)")
            elif indicators['price_vs_ma20'] < 0 and indicators['price_vs_ma50'] < 0:
                signals.append("단기/중기 이평선 하회 (하락 추세)")

        # 전체적인 추천
        buy_signals = len([s for s in signals if "매수" in s or "골든크로스" in s or "상승" in s])
        sell_signals = len([s for s in signals if "매도" in s or "데드크로스" in s or "하락" in s])

        if buy_signals > sell_signals:
            recommendation = "매수 추천"
        elif sell_signals > buy_signals:
            recommendation = "매도 추천"
        else:
            recommendation = "관망 추천"

        return {
            "signals": signals,
            "recommendation": recommendation
        }

    async def fetch_stock_news(self, symbol: str, limit: int = 5) -> List[Dict[str, str]]:
        """주식 관련 최신 뉴스 가져오기"""
        try:
            stock = yf.Ticker(symbol)
            news = stock.news

            if not news:
                return []

            news_list = []
            for item in news[:limit]:
                news_content = item.get('content', item)

                title = news_content.get('title', 'N/A')
                description = news_content.get('description', news_content.get('summary', ''))

                # Publisher 정보 추출
                provider = news_content.get('provider', {})
                if isinstance(provider, dict):
                    publisher = provider.get('displayName', 'N/A')
                else:
                    publisher = str(provider) if provider else 'N/A'

                # Link 정보 추출
                link_data = news_content.get('canonicalUrl', news_content.get('clickThroughUrl', {}))
                if isinstance(link_data, dict):
                    link = link_data.get('url', 'N/A')
                else:
                    link = str(link_data) if link_data else 'N/A'

                # 발행시간 추출
                pub_date = news_content.get('pubDate', news_content.get('displayTime', ''))

                news_list.append({
                    "title": title,
                    "description": description,
                    "publisher": publisher,
                    "link": link,
                    "published": pub_date if pub_date else 'N/A'
                })

            return news_list

        except Exception as e:
            logger.error(f"뉴스 가져오기 오류 ({symbol}): {str(e)}")
            return []

    async def summarize_news_with_claude(self, title: str, description: str, symbol: str) -> str:
        """Claude API를 사용하여 뉴스를 한국어로 요약"""
        global anthropic_client

        if not anthropic_client:
            return f"{symbol} 관련 뉴스: {title[:50]}..."

        try:
            # 요약용 프롬프트 구성
            content = f"제목: {title}\n"
            if description and description.strip():
                content += f"내용: {description}\n"

            prompt = f"""다음 주식 뉴스를 한국어로 간결하게 요약해주세요. 
투자자 관점에서 중요한 핵심 내용만 1-2문장으로 정리해주세요.

{content}

주식 종목: {symbol}

요약 형식: 핵심 내용을 명확하고 간단하게 한국어로 표현"""

            response = anthropic_client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=200,
                temperature=0.3,
                messages=[{
                    "role": "user",
                    "content": prompt
                }]
            )

            summary = response.content[0].text.strip()
            return summary if summary else f"{symbol} 관련: {title[:30]}..."

        except Exception as e:
            logger.error(f"Claude 뉴스 요약 오류: {e}")
            # 폴백: 간단한 제목 기반 요약
            return f"{symbol} 관련: {title[:50]}..."


# FastMCP 앱 생성
app = FastMCP("AI Robot Stock Analyzer")


@app.tool()
def get_stock_analysis(symbol: str) -> str:
    """특정 주식의 기술적 분석 및 추천을 제공합니다"""
    try:
        symbol = symbol.upper().strip()

        # 주식 데이터 가져오기
        stock = yf.Ticker(symbol)
        hist = stock.history(period="6mo")

        if hist.empty:
            return f"❌ {symbol} 주식 데이터를 찾을 수 없습니다."

        # 기본 정보
        info = stock.info
        company_name = info.get('longName', symbol)
        current_price = hist['Close'].iloc[-1]
        prev_close = hist['Close'].iloc[-2]
        change = current_price - prev_close
        change_percent = (change / prev_close) * 100

        # 기술적 지표 계산
        analyzer = StockAnalyzer()
        indicators = analyzer.calculate_technical_indicators(hist)
        sentiment = analyzer.analyze_sentiment(indicators)

        # 결과 포맷팅 (조건부 포맷팅 개선)
        rsi_str = f"{indicators['rsi']:.2f}" if indicators.get('rsi') else 'N/A'
        macd_str = f"{indicators['macd']:.4f}" if indicators.get('macd') else 'N/A'
        ma20_str = f"${indicators['ma20']:.2f}" if indicators.get('ma20') else 'N/A'
        ma50_str = f"${indicators['ma50']:.2f}" if indicators.get('ma50') else 'N/A'
        price_vs_ma20_str = f"{indicators['price_vs_ma20']:+.2f}%" if indicators.get('price_vs_ma20') else 'N/A'

        result = f"""📊 **{company_name} ({symbol}) 주식 분석**

💰 **현재 가격**: ${current_price:.2f}
📈 **전일 대비**: {change:+.2f} ({change_percent:+.2f}%)

🔍 **기술적 지표**:
- RSI: {rsi_str}
- MACD: {macd_str}
- 20일 이평: {ma20_str}
- 50일 이평: {ma50_str}
- 현재가 vs 20일 이평: {price_vs_ma20_str}

📋 **분석 신호**:
{chr(10).join(['- ' + signal for signal in sentiment.get('signals', [])])}

🎯 **투자 추천**: {sentiment.get('recommendation', 'N/A')}"""

        return result

    except Exception as e:
        logger.error(f"주식 분석 오류: {str(e)}")
        return f"❌ 분석 중 오류가 발생했습니다: {str(e)}"


@app.tool()
def get_ai_robot_stocks_overview() -> str:
    """AI 및 로봇 관련 주요 종목들의 전체 개요를 제공합니다"""
    try:
        overview_data = []

        for symbol, name in AI_ROBOT_STOCKS.items():
            try:
                stock = yf.Ticker(symbol)
                hist = stock.history(period="5d")

                if not hist.empty:
                    current_price = hist['Close'].iloc[-1]
                    prev_close = hist['Close'].iloc[-2] if len(hist) > 1 else current_price
                    change_percent = ((current_price - prev_close) / prev_close) * 100

                    overview_data.append({
                        "symbol": symbol,
                        "name": name,
                        "price": current_price,
                        "change": change_percent
                    })
                else:
                    logger.warning(f"{symbol} 데이터가 비어있음 - 건너뜀")
            except Exception as e:
                logger.warning(f"{symbol} 데이터 가져오기 실패 (건너뜀): {str(e)}")
                continue

        # 성과 기준으로 정렬
        overview_data.sort(key=lambda x: x['change'], reverse=True)

        result = "🤖 **AI & 로봇 관련 주식 현황** 🤖\n\n"
        result += "| 종목 | 회사명 | 현재가 | 등락률 |\n"
        result += "|------|--------|--------|--------|\n"

        for stock in overview_data:
            emoji = "🔥" if stock['change'] > 5 else "📈" if stock['change'] > 0 else "📉" if stock[
                                                                                               'change'] < -5 else "📊"
            result += f"| {stock['symbol']} | {stock['name'][:20]}... | ${stock['price']:.2f} | {stock['change']:+.2f}% {emoji} |\n"

        return result

    except Exception as e:
        logger.error(f"개요 생성 오류: {str(e)}")
        return f"❌ 개요 생성 중 오류가 발생했습니다: {str(e)}"


@app.tool()
async def get_stock_news(symbol: str, limit: int = 5) -> str:
    """특정 주식의 최신 뉴스를 가져옵니다"""
    try:
        symbol = symbol.upper().strip()

        async with StockAnalyzer() as analyzer:
            news_list = await analyzer.fetch_stock_news(symbol, limit)

        if not news_list:
            return f"""📰 **{symbol} 뉴스 정보**

❌ 현재 {symbol}에 대한 최신 뉴스를 Yahoo Finance에서 가져올 수 없습니다.

🔍 **대안 방법**:
• Yahoo Finance: https://finance.yahoo.com/quote/{symbol}/news
• Google 뉴스에서 "{AI_ROBOT_STOCKS.get(symbol, symbol)} stock news" 검색"""

        # 모든 뉴스가 N/A인지 확인
        valid_news = [news for news in news_list if news['title'] != 'N/A' and news['title'] != '']

        if not valid_news:
            return f"""📰 **{symbol} 뉴스 정보**

⚠️ 뉴스 데이터를 가져왔으나 모든 항목이 비어있습니다.
Yahoo Finance API 응답 형식이 변경된 것 같습니다."""

        # Claude API 사용 가능 여부 확인
        if not anthropic_client:
            result = f"📰 **{symbol} 최신 뉴스** (요약 기능 제한) 📰\n\n"
            result += "⚠️ ANTHROPIC_API_KEY가 설정되지 않아 뉴스 요약이 제한됩니다.\n\n"
        else:
            result = f"📰 **{symbol} 최신 뉴스** 📰\n\n"

        for i, news in enumerate(news_list, 1):
            if anthropic_client:
                # Claude API를 사용한 실제 뉴스 요약
                korean_summary = await analyzer.summarize_news_with_claude(
                    news['title'],
                    news.get('description', ''),
                    symbol
                )
            else:
                # 폴백: 간단한 제목 기반 표시
                korean_summary = f"{symbol} 관련: {news['title'][:50]}..."

            result += f"**{i}. {korean_summary}**\n"
            result += f"📄 원제: {news['title']}\n"
            if news['published'] != 'N/A':
                result += f"📅 {news['published']}\n"
            if news['publisher'] != 'N/A':
                result += f"📰 {news['publisher']}\n"
            if news['link'] != 'N/A':
                result += f"🔗 [기사 보기]({news['link']})\n"
            result += "\n"

        return result

    except Exception as e:
        logger.error(f"뉴스 도구 오류: {str(e)}")
        return f"""❌ **뉴스 가져오기 중 오류 발생**

**오류 내용**: {str(e)}

🔍 **대안 뉴스 소스**:
• Yahoo Finance: https://finance.yahoo.com/quote/{symbol}/news"""


@app.tool()
def get_investment_recommendation() -> str:
    """현재 AI/로봇 섹터의 투자 추천을 제공합니다"""
    try:
        # 주요 종목들 분석
        recommendations = []
        priority_stocks = ["NVDA", "TSLA", "ISRG", "PLTR", "PATH"]

        for symbol in priority_stocks:
            try:
                stock = yf.Ticker(symbol)
                hist = stock.history(period="3mo")

                if not hist.empty:
                    analyzer = StockAnalyzer()
                    indicators = analyzer.calculate_technical_indicators(hist)
                    sentiment = analyzer.analyze_sentiment(indicators)

                    current_price = hist['Close'].iloc[-1]
                    month_ago_price = hist['Close'].iloc[-20] if len(hist) >= 20 else hist['Close'].iloc[0]
                    monthly_return = ((current_price - month_ago_price) / month_ago_price) * 100

                    recommendations.append({
                        "symbol": symbol,
                        "name": AI_ROBOT_STOCKS[symbol],
                        "recommendation": sentiment.get('recommendation', 'N/A'),
                        "monthly_return": monthly_return,
                        "signals": sentiment.get('signals', [])
                    })
            except Exception as e:
                logger.warning(f"{symbol} 분석 실패: {str(e)}")
                continue

        # 추천 등급별 분류
        buy_stocks = [r for r in recommendations if "매수" in r['recommendation']]
        hold_stocks = [r for r in recommendations if "관망" in r['recommendation']]
        sell_stocks = [r for r in recommendations if "매도" in r['recommendation']]

        result = "🎯 **AI/로봇 섹터 투자 추천** 🎯\n\n"

        if buy_stocks:
            result += "🟢 **매수 추천**:\n"
            for stock in sorted(buy_stocks, key=lambda x: x['monthly_return'], reverse=True):
                result += f"- **{stock['symbol']}** ({stock['name'][:30]}...)\n"
                result += f"  월간 수익률: {stock['monthly_return']:+.2f}%\n"
                result += f"  핵심 신호: {stock['signals'][0] if stock['signals'] else 'N/A'}\n\n"

        if hold_stocks:
            result += "🟡 **관망 추천**:\n"
            for stock in hold_stocks:
                result += f"- **{stock['symbol']}** ({stock['name'][:30]}...)\n\n"

        if sell_stocks:
            result += "🔴 **매도 고려**:\n"
            for stock in sell_stocks:
                result += f"- **{stock['symbol']}** ({stock['name'][:30]}...)\n\n"

        # 섹터 전망
        result += "📊 **섹터 전망 (2025)**:\n"
        result += "- 🚀 로봇 시장 규모: 2030년까지 $218B 성장 예상 (CAGR 14%)\n"
        result += "- 🤖 협동 로봇(Cobot) 판매량: 2025-2045년 6,100% 증가 예상\n"
        result += "- 🧠 AI 통합 로봇의 급성장으로 새로운 투자 기회 창출\n"
        result += "- ⚡ NVIDIA Jetson Thor 2025년 하반기 출시로 휴머노이드 로봇 가속화\n"

        return result

    except Exception as e:
        logger.error(f"투자 추천 생성 오류: {str(e)}")
        return f"❌ 투자 추천 생성 중 오류가 발생했습니다: {str(e)}"

async def summarize_news_with_claude(self, title: str, description: str, symbol: str) -> str:
    """Claude API를 사용하여 뉴스를 한국어로 요약"""
    global anthropic_client

    if not anthropic_client:
        return f"{symbol} 관련 뉴스: {title[:50]}..."

    try:
        # 요약용 프롬프트 구성
        content = f"제목: {title}\n"
        if description and description.strip():
            content += f"내용: {description}\n"

        prompt = f"""다음 주식 뉴스를 한국어로 간결하게 요약해주세요. 
투자자 관점에서 중요한 핵심 내용만 1-2문장으로 정리해주세요.

{content}

주식 종목: {symbol}

요약 형식: 핵심 내용을 명확하고 간단하게 한국어로 표현"""

        response = anthropic_client.messages.create(
            model="claude-3-5-sonnet-20241022",
            max_tokens=200,
            temperature=0.3,
            messages=[{
                "role": "user",
                "content": prompt
            }]
        )

        summary = response.content[0].text.strip()
        return summary if summary else f"{symbol} 관련: {title[:30]}..."

    except Exception as e:
        logger.error(f"Claude 뉴스 요약 오류: {e}")
        # 폴백: 간단한 제목 기반 요약
        return f"{symbol} 관련: {title[:50]}...""""
AI 및 로봇 관련 주식 분석 및 추천 MCP 서버 (수정된 버전)
최신 뉴스, 주가 분석, 기술적 지표 분석을 통한 투자 추천 서비스
"""


if __name__ == "__main__":
    print("🤖 AI/로봇 주식 분석 MCP 서버 시작...")
    print("📊 사용 가능한 도구:")
    print("  • get_stock_analysis: 특정 주식 분석")
    print("  • get_ai_robot_stocks_overview: AI/로봇 주식 현황")
    print("  • get_stock_news: 최신 뉴스")
    print("  • get_investment_recommendation: 투자 추천")
    print("\n🚀 서버가 실행됩니다...")

    # FastMCP 앱 실행
    app.run()