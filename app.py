from dotenv import load_dotenv

load_dotenv()

import os

import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


llm = ChatOpenAI(
    model_name="gpt-4o-mini",
    temperature=0.5,
)


def ask_expert(user_text: str, expert_type: str) -> str:
    """
    入力テキスト（user_text）と
    ラジオボタンで選択した専門家タイプ（expert_type: "A" or "B"）
    を受け取り、LLMからの回答テキストを返す。
    """

    # 専門家タイプごとに system メッセージを切り替える
    if expert_type == "A":
        system_content = (
            "あなたは『仕事と家庭の両立』に詳しいライフプランの専門家です。"
            "現実的で無理のないアドバイスを日本語で丁寧に行ってください。"
        )
    elif expert_type == "B":
        system_content = (
            "あなたは『プログラミング学習』に詳しいメンターです。"
            "初心者にも分かりやすく、具体的なステップを提案してください。"
        )
    else:
        
        system_content = "You are a helpful assistant."

    
    messages = [
        SystemMessage(content=system_content),
        HumanMessage(content=user_text),
    ]

    
    result = llm.invoke(messages)

    
    return result.content



def main():
    
    st.title("LLM専門家相談アプリ（LangChain + Streamlit）")

    
    st.markdown(
        """
### アプリ概要
このアプリは、**LangChain** と **OpenAI の ChatGPT（gpt-4o-mini）** を利用した  
「専門家に相談できる」デモアプリです。

- 上のラジオボタンで、相談したい専門家の種類を選びます。
  - **A：仕事と家庭の両立アドバイザー**
  - **B：プログラミング学習メンター**
- 下の入力欄に、相談したい内容や質問を日本語で入力してください。
- 「相談する」ボタンを押すと、選択した専門家として LLM が回答します。
        """
    )

    # 専門家の種類選択（ラジオボタン）
    expert_choice = st.radio(
        "相談したい専門家を選んでください：",
        options=["A：仕事と家庭の両立アドバイザー", "B：プログラミング学習メンター"],
        index=0,
    )

    
    if expert_choice.startswith("A"):
        expert_type = "A"
    else:
        expert_type = "B"

    
    user_text = st.text_area(
        "相談内容 / 質問を入力してください：",
        height=150,
        placeholder="例）フルタイムで働きながら、家族との時間も大切にしたいのですが、時間の使い方のコツはありますか？",
    )

    # 送信ボタン
    if st.button("相談する"):
        if not user_text.strip():
            st.warning("相談内容が入力されていません。テキストを入力してください。")
        else:
            with st.spinner("専門家が回答を考えています..."):
                answer = ask_expert(user_text, expert_type)

            st.subheader("回答結果")
            st.markdown(answer)


if __name__ == "__main__":
    main()
