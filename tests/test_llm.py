from openai import OpenAI
# Configured by environment variables
LOCAL_LLM_MODEL = "agent_llm"  # 大语言模型
LOCAL_LLM_URL = "http://localhost:20265/v1"  # LLM API地址
LOCAL_LLM_KEY = "EMPTY"  # LLM API密钥
client = OpenAI(base_url=LOCAL_LLM_URL, api_key=LOCAL_LLM_KEY)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": "file:///root/zhb/ai-companion-uat/server_v4/data/upload/user002user001/user002user001_image.png"
                }
            },
            {
                "type": "text",
                "text": "图片中的人物性别是什么？直接给出答案，不要解释。"
            }
        ]
    }
]

chat_response = client.chat.completions.create(
    model=LOCAL_LLM_MODEL,
    messages=messages,
    max_tokens=81920,
    temperature=1.0,
    top_p=0.95,
    presence_penalty=1.5,
    extra_body={
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }, 
)
print(chat_response.choices[0].message.content)