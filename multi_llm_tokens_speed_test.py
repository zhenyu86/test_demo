import requests
import time
import sys
import json
import statistics

sys.stdout.reconfigure(encoding='utf-8')

# ---------- 配置 ----------
url = "https://xx/v1/messages"#电信
TEST_CONTENT = "请详细介绍一下人工智能的发展历史，从1950年图灵测试开始，讲到21世纪初的深度学习革命，用清晰的分段和逻辑顺序回答，确保内容完整专业。"

headers = {
    "Content-Type": "application/json",
    "x-api-key": "xx",
    "anthropic-version": "2023-06-01"
}

# 电信
MODELS = [
    "kimi-k2.5",
    "glm-5",
    "MiniMax-M2.5",
    'xx'
]

# 每个模型运行次数
RUNS_PER_MODEL = 5

# 是否在测试时实时打印生成的内容（设为 False 可减少输出）
PRINT_STREAM_CONTENT = False

# ---------- 单次测试函数 ----------
def test_single_run(model_name):
    """执行一次流式请求，返回各项统计指标"""
    payload = {
        "model": model_name,
        "max_tokens": 200,
        "temperature": 0.7,
        "messages": [{"role": "user", "content": TEST_CONTENT}],
        "stream": True
    }

    start_time = time.time()
    first_token_time = None
    reply_chunks = []
    input_tokens = 0
    output_tokens = 0

    try:
        response = requests.post(url, headers=headers, json=payload, stream=True, timeout=180)
        # response.raise_for_status()
        response.encoding = 'utf-8'  # 强制 UTF-8

        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data: "):
                data_str = line[6:]
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type")

                if event_type == "message_start":
                    input_tokens = event.get("message", {}).get("usage", {}).get("input_tokens", 0)

                elif event_type == "message_delta":
                    output_tokens = event.get("usage", {}).get("output_tokens", 0)

                elif event_type == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            if first_token_time is None:
                                first_token_time = time.time()
                            reply_chunks.append(text)
                            if PRINT_STREAM_CONTENT:
                                print(text, end="", flush=True)

                elif event_type == "message_stop":
                    break

    except Exception as e:
        print(f"\n[错误] 模型 {model_name} 请求失败: {e}")
        return None

    elapsed_time = time.time() - start_time
    ttft = (first_token_time - start_time) if first_token_time else None

    reply = "".join(reply_chunks)
    output_chars = len(reply)

    # 计算指标
    output_tokens_per_sec = output_tokens / elapsed_time if elapsed_time > 0 else 0
    chars_per_sec = output_chars / elapsed_time if elapsed_time > 0 else 0
    print('=='*20)
    print("input_tokens:", input_tokens)
    print("output_tokens:", output_tokens)
    print("total_token:", input_tokens + output_tokens)
    print("response:",response)
    print("message:",reply_chunks[:20])
    print('==' * 20)
    return {
        "model": model_name,
        "elapsed_time": elapsed_time,
        "ttft": ttft,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "output_chars": output_chars,
        "tokens_per_sec": output_tokens_per_sec,
        "chars_per_sec": chars_per_sec,
    }

# ---------- 主测试流程 ----------
def main():
    print("=" * 70)
    print("多模型性能测试")
    print(f"每个模型运行次数: {RUNS_PER_MODEL}")
    print(f"测试内容: {TEST_CONTENT[:50]}...")
    print("=" * 70)

    all_results = {}  # model_name -> list of run results

    for model in MODELS:
        print(f"\n--- 测试模型: {model} ---")
        model_results = []
        for run_idx in range(1, RUNS_PER_MODEL + 1):
            print(f"  运行 {run_idx}/{RUNS_PER_MODEL} ... ", end="", flush=True)
            result = test_single_run(model)
            if result:
                model_results.append(result)
                print(f"完成 (耗时 {result['elapsed_time']:.2f}s, {result['tokens_per_sec']:.2f} tok/s)")
            else:
                print("失败")
            # 请求间隔，避免触发限流
            time.sleep(1)

        if model_results:
            all_results[model] = model_results
        else:
            print(f"  模型 {model} 所有运行均失败，跳过统计。")

    # ---------- 汇总统计 ----------
    print("\n" + "=" * 70)
    print("测试结果汇总")
    print("=" * 70)

    for model, results in all_results.items():
        if not results:
            continue

        # 提取各项指标的列表
        ttft_list = [r["ttft"] for r in results if r["ttft"] is not None]
        elapsed_list = [r["elapsed_time"] for r in results]
        tokens_per_sec_list = [r["tokens_per_sec"] for r in results]
        chars_per_sec_list = [r["chars_per_sec"] for r in results]
        output_tokens_list = [r["output_tokens"] for r in results]
        output_chars_list = [r["output_chars"] for r in results]

        print(f"\n模型: {model}")
        print("-" * 40)
        print(f"成功运行次数: {len(results)}/{RUNS_PER_MODEL}")

        # 平均值计算
        avg_ttft = statistics.mean(ttft_list) if ttft_list else 0
        avg_elapsed = statistics.mean(elapsed_list)
        avg_tok_per_sec = statistics.mean(tokens_per_sec_list)
        avg_char_per_sec = statistics.mean(chars_per_sec_list)
        avg_output_tokens = statistics.mean(output_tokens_list)
        avg_output_chars = statistics.mean(output_chars_list)

        # 标准差（可选）
        std_tok_per_sec = statistics.stdev(tokens_per_sec_list) if len(tokens_per_sec_list) > 1 else 0
        std_char_per_sec = statistics.stdev(chars_per_sec_list) if len(chars_per_sec_list) > 1 else 0

        print(f"平均 TTFT:              {avg_ttft:.3f} 秒")
        print(f"平均总耗时:             {avg_elapsed:.3f} 秒")
        print(f"平均输出 token 数:      {avg_output_tokens:.1f}")
        print(f"平均输出字符数:         {avg_output_chars:.1f}")
        print(f"平均输出速度 (token/s): {avg_tok_per_sec:.2f} ± {std_tok_per_sec:.2f}")
        print(f"平均输出速度 (字符/s):  {avg_char_per_sec:.2f} ± {std_char_per_sec:.2f}")

    # 跨模型对比简表
    print("\n" + "=" * 70)
    print("跨模型对比 (平均值)")
    print("=" * 70)
    print(f"{'模型':<25} {'TTFT(s)':<10} {'耗时(s)':<10} {'tok/s':<12} {'字符/s':<12}")
    print("-" * 70)
    for model, results in all_results.items():
        ttft_avg = statistics.mean([r["ttft"] for r in results if r["ttft"] is not None]) if any(r["ttft"] for r in results) else 0
        elapsed_avg = statistics.mean([r["elapsed_time"] for r in results])
        tok_avg = statistics.mean([r["tokens_per_sec"] for r in results])
        char_avg = statistics.mean([r["chars_per_sec"] for r in results])
        print(f"{model:<25} {ttft_avg:<10.3f} {elapsed_avg:<10.3f} {tok_avg:<12.2f} {char_avg:<12.2f}")

if __name__ == "__main__":
    main()