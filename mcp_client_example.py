"""
AI/로봇 주식 분석 MCP 클라이언트 (수정된 버전)
UTF-8 인코딩 문제 해결 및 개선된 오류 처리
"""

import asyncio
import json
import os
import sys
from typing import Optional
from contextlib import AsyncExitStack
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from anthropic import Anthropic
from dotenv import load_dotenv

# UTF-8 인코딩 설정
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stdin.encoding != 'utf-8':
    sys.stdin.reconfigure(encoding='utf-8')

load_dotenv()


class StockAnalysisClient:
    def __init__(self):
        self.session: Optional[ClientSession] = None
        api_key = os.getenv('ANTHROPIC_API_KEY')
        if not api_key:
            print("❌ ANTHROPIC_API_KEY가 .env 파일에 설정되지 않았습니다!")
            print("📝 .env 파일에 다음과 같이 설정하세요:")
            print("ANTHROPIC_API_KEY=your_api_key_here")
            sys.exit(1)
        self.anthropic = Anthropic(api_key=api_key)

    async def connect_to_server(self, server_script_path: str):
        """MCP 서버에 연결"""
        self.exit_stack = AsyncExitStack()

        # 서버 매개변수 설정
        server_params = StdioServerParameters(
            command="python",
            args=[server_script_path],
        )

        print(f"🔄 MCP 서버 연결 중... ({server_script_path})")

        # stdio 클라이언트 생성 및 세션 시작
        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )

        self.session = await self.exit_stack.enter_async_context(
            ClientSession(stdio_transport[0], stdio_transport[1])
        )

        # 서버 초기화
        await self.session.initialize()
        print("✅ MCP 서버에 연결되었습니다!")

        # 사용 가능한 도구 확인
        tools_response = await self.session.list_tools()
        print(f"📋 사용 가능한 도구 ({len(tools_response.tools)}개):")
        for tool in tools_response.tools:
            print(f"  • {tool.name}")

    async def disconnect(self):
        """서버 연결 해제"""
        if hasattr(self, 'exit_stack'):
            await self.exit_stack.aclose()
            print("❌ 서버 연결이 해제되었습니다.")

    async def call_tool_direct(self, tool_name: str, arguments: dict):
        """도구 직접 호출"""
        if not self.session:
            raise RuntimeError("서버에 먼저 연결하세요!")

        try:
            print(f"🔧 도구 실행 중: {tool_name}")
            result = await self.session.call_tool(tool_name, arguments)
            return result.content[0].text if result.content else "결과 없음"
        except Exception as e:
            return f"❌ 오류: {str(e)}"

    async def process_with_claude(self, user_query: str) -> str:
        """Claude를 통해 질의 처리"""
        if not self.session:
            raise RuntimeError("서버에 먼저 연결하세요!")

        print("🤔 Claude가 분석 중...")

        # UTF-8 인코딩 보장
        user_query = user_query.encode('utf-8', errors='ignore').decode('utf-8')

        # 사용 가능한 도구 목록 가져오기
        tools_response = await self.session.list_tools()
        available_tools = [{
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.inputSchema
        } for tool in tools_response.tools]

        messages = [{"role": "user", "content": user_query}]

        try:
            # Claude API 호출 (최신 모델 사용)
            print("messages: ", messages)
            response = self.anthropic.messages.create(
                model="claude-3-5-sonnet-20241022",  # 경고가 있지만 작동함
                max_tokens=4000,
                messages=messages,
                tools=available_tools
            )

            # 응답 처리
            final_response = []
            print("response.content")
            print(response.content)
            print("r------------")
            for content in response.content:
                if content.type == 'text':
                    final_response.append(content.text)
                elif content.type == 'tool_use':
                    # 도구 실행
                    tool_name = content.name
                    tool_args = content.input

                    print(f"🔧 도구 실행: {tool_name}")

                    try:
                        tool_result = await self.session.call_tool(tool_name, tool_args)
                        result_text = tool_result.content[0].text if tool_result.content else "결과 없음"
                        final_response.append(f"\n📊 {tool_name} 결과:\n{result_text}")
                    except Exception as e:
                        error_msg = f"도구 실행 오류: {str(e)}"
                        final_response.append(f"\n❌ {error_msg}")

            return "\n".join(final_response)

        except Exception as e:
            return f"❌ Claude 처리 중 오류: {str(e)}"


async def main():
    """메인 실행 함수"""
    client = StockAnalysisClient()

    try:
        # 서버 연결
        server_path = "fixed_ai_robot_stock_server.py"  # 수정된 서버 사용

        if not os.path.exists(server_path):
            print(f"❌ 서버 파일을 찾을 수 없습니다: {server_path}")
            print("📝 다음 중 하나를 확인하세요:")
            print("  • fixed_ai_robot_stock_server.py 파일이 있는지 확인")
            print("  • ai_robot_stock_server.py 파일이 있는지 확인")

            # 대체 파일 확인
            if os.path.exists("ai_robot_stock_server.py"):
                server_path = "ai_robot_stock_server.py"
                print(f"✅ 대체 서버 파일 사용: {server_path}")
            else:
                return

        await client.connect_to_server(server_path)

        print("\n🤖 AI/로봇 주식 분석 서비스에 오신 것을 환영합니다!")
        print("💡 예시 질문들:")
        print("- NVDA 주식 분석해줘")
        print("- AI 로봇 관련 주식 현황 보여줘")
        print("- TSLA 최신 뉴스 알려줘")
        print("- 투자 추천해줘")
        print("- help: 직접 도구 테스트")
        print("- quit 또는 exit로 종료\n")

        # 대화형 루프
        while True:
            try:
                user_input = input("\n💬 질문을 입력하세요: ").strip()

                if user_input.lower() in ['quit', 'exit', '종료', 'q']:
                    break
                elif user_input.lower() == 'help':
                    print("\n📖 직접 도구 테스트:")
                    print("1. 'test overview': AI/로봇 주식 현황")
                    print("2. 'test nvda': NVDA 주식 분석")
                    print("3. 'test tsla news': TSLA 뉴스")
                    print("4. 'test recommend': 투자 추천")
                    continue
                elif user_input.lower().startswith('test '):
                    # 직접 도구 테스트
                    test_cmd = user_input[5:].strip().lower()
                    if test_cmd == 'overview':
                        result = await client.call_tool_direct("get_ai_robot_stocks_overview", {})
                        print(f"\n📈 AI/로봇 주식 현황:\n{result}")
                    elif test_cmd == 'nvda':
                        result = await client.call_tool_direct("get_stock_analysis", {"symbol": "NVDA"})
                        print(f"\n📊 NVDA 분석:\n{result}")
                    elif test_cmd == 'tsla news':
                        result = await client.call_tool_direct("get_stock_news", {"symbol": "TSLA", "limit": 3})
                        print(f"\n📰 TSLA 뉴스:\n{result}")
                    elif test_cmd == 'recommend':
                        result = await client.call_tool_direct("get_investment_recommendation", {})
                        print(f"\n🎯 투자 추천:\n{result}")
                    else:
                        print("❌ 알 수 없는 테스트 명령어입니다. 'help'를 확인하세요.")
                    continue

                if not user_input:
                    continue

                try:
                    # Claude를 통한 스마트 응답
                    response = await client.process_with_claude(user_input)
                    print(f"\n🎯 답변:\n{response}")

                except Exception as e:
                    print(f"\n❌ 오류 발생: {str(e)}")

                    # 폴백: 직접 도구 호출
                    print("🔄 직접 도구 호출로 대체합니다...")
                    if any(word in user_input.lower() for word in ['nvda', '엔비디아']):
                        result = await client.call_tool_direct("get_stock_analysis", {"symbol": "NVDA"})
                        print(f"\n📊 NVDA 분석:\n{result}")
                    elif any(word in user_input.lower() for word in ['tsla', '테슬라']):
                        result = await client.call_tool_direct("get_stock_analysis", {"symbol": "TSLA"})
                        print(f"\n📊 TSLA 분석:\n{result}")
                    elif any(word in user_input.lower() for word in ['현황', 'overview', '전체']):
                        result = await client.call_tool_direct("get_ai_robot_stocks_overview", {})
                        print(f"\n📈 AI/로봇 주식 현황:\n{result}")
                    elif any(word in user_input.lower() for word in ['추천', 'recommend']):
                        result = await client.call_tool_direct("get_investment_recommendation", {})
                        print(f"\n🎯 투자 추천:\n{result}")
                    else:
                        print("💡 다음 명령어를 시도해보세요: 'test overview', 'test nvda', 'test recommend'")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"\n❌ 입력 처리 오류: {str(e)}")

    except KeyboardInterrupt:
        print("\n⏹️ 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n❌ 예상치 못한 오류: {str(e)}")
    finally:
        await client.disconnect()


# 개별 도구 테스트 함수
async def test_individual_tools():
    """개별 도구 테스트"""
    client = StockAnalysisClient()

    try:
        server_path = "ai_robot_stock_server.py"

        await client.connect_to_server(server_path)

        print("🧪 개별 도구 테스트 시작...\n")

        tests = [
            ("AI/로봇 주식 현황", "get_ai_robot_stocks_overview", {}),
            ("NVDA 주식 분석", "get_stock_analysis", {"symbol": "NVDA"}),
            ("TSLA 뉴스", "get_stock_news", {"symbol": "TSLA", "limit": 3}),
            ("투자 추천", "get_investment_recommendation", {})
        ]

        for i, (name, tool_name, args) in enumerate(tests, 1):
            print(f"{i}️⃣ {name} 테스트:")
            result = await client.call_tool_direct(tool_name, args)
            print(result)
            print("\n" + "=" * 60 + "\n")

    except Exception as e:
        print(f"❌ 테스트 중 오류: {str(e)}")
    finally:
        await client.disconnect()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # 테스트 모드
        asyncio.run(test_individual_tools())
    else:
        # 대화형 모드
        asyncio.run(main())