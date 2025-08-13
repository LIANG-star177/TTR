import re

def test_format_reward():
    pattern = r"<think>\s*.*?\s*</think>\s*<answer>\s*.*?\s*</answer>"
    
    test_cases = [
        {
            "name": "✅ 正确格式（换行）",
            "input": "<think>\n用户希望了解孩子抚养权的问题。\n</think>\n<answer>\n优化后的 Query: 我想争取孩子抚养权，我收入较好，是否能成功？\n</answer>",
            "expected": True
        },
        {
            "name": "✅ 正确格式（无换行但有空格）",
            "input": "<think> 用户希望了解抚养权 </think> <answer> 优化后的 Query: xxx </answer>",
            "expected": True
        },
        {
            "name": "❌ 错误格式（缺少 <think>）",
            "input": "用户希望了解抚养权</think>\n<answer>\n优化后的 Query: xxx\n</answer>",
            "expected": False
        },
        {
            "name": "❌ 错误格式（缺少 </answer>）",
            "input": "<think>\nxxx\n</think>\n<answer>\nxxx",
            "expected": False
        },
        {
            "name": "❌ 错误格式（顺序颠倒）",
            "input": "<answer>\nxxx\n</answer>\n<think>\nxxx\n</think>",
            "expected": False
        },
        {
            "name": "❌ 错误格式（标签外还有内容）",
            "input": "前缀\n<think>\nxxx\n</think>\n<answer>\nxxx\n</answer>\n后缀",
            "expected": False  # 只有完全匹配时才为True
        }
    ]

    for case in test_cases:
        match = re.fullmatch(pattern, case["input"], re.DOTALL)
        result = match is not None
        status = "✅" if result == case["expected"] else "❌"
        print(f"{status} {case['name']} — Expected: {case['expected']}, Got: {result}")

if __name__ == "__main__":
    test_format_reward()
