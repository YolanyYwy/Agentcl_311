#!/usr/bin/env python3
"""
API Keys 管理和测试工具

功能：
1. 测试多个 API keys 是否有效
2. 检查每个 key 的流量配额
3. 生成训练脚本配置
"""

import argparse
import json
import sys
import time
from typing import List, Dict
import requests


def test_single_key(api_base: str, api_key: str, model: str = "gpt_oss_120b") -> Dict:
    """测试单个 API key 是否有效"""
    url = f"{api_base}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 10,
        "stream": False,
    }

    try:
        response = requests.post(url, json=payload, headers=headers, timeout=30)

        if response.status_code == 200:
            return {
                "status": "success",
                "key": api_key[:10] + "...",
                "message": "Key is valid",
            }
        elif response.status_code == 401:
            return {
                "status": "error",
                "key": api_key[:10] + "...",
                "message": "Invalid API key",
            }
        elif response.status_code == 429:
            return {
                "status": "warning",
                "key": api_key[:10] + "...",
                "message": "Rate limit exceeded",
            }
        else:
            return {
                "status": "error",
                "key": api_key[:10] + "...",
                "message": f"HTTP {response.status_code}: {response.text[:100]}",
            }
    except requests.exceptions.Timeout:
        return {
            "status": "error",
            "key": api_key[:10] + "...",
            "message": "Request timeout",
        }
    except Exception as e:
        return {
            "status": "error",
            "key": api_key[:10] + "...",
            "message": f"Error: {str(e)}",
        }


def test_all_keys(api_base: str, api_keys: List[str], model: str = "gpt_oss_120b") -> List[Dict]:
    """测试所有 API keys"""
    results = []

    print(f"\n{'='*60}")
    print(f"Testing {len(api_keys)} API keys...")
    print(f"{'='*60}\n")

    for i, key in enumerate(api_keys, 1):
        print(f"[{i}/{len(api_keys)}] Testing key {key[:10]}...", end=" ", flush=True)

        result = test_single_key(api_base, key, model)
        results.append(result)

        # 打印结果
        if result["status"] == "success":
            print("[OK]")
        elif result["status"] == "warning":
            print(f"[WARNING] {result['message']}")
        else:
            print(f"[FAIL] {result['message']}")

        # 避免请求过快
        if i < len(api_keys):
            time.sleep(1)

    return results


def print_summary(results: List[Dict]):
    """打印测试结果摘要"""
    success_count = sum(1 for r in results if r["status"] == "success")
    warning_count = sum(1 for r in results if r["status"] == "warning")
    error_count = sum(1 for r in results if r["status"] == "error")

    print(f"\n{'='*60}")
    print("Test Summary")
    print(f"{'='*60}")
    print(f"Total keys: {len(results)}")
    print(f"Valid keys: {success_count} [OK]")
    print(f"Rate limited: {warning_count} [WARNING]")
    print(f"Invalid keys: {error_count} [FAIL]")
    print(f"{'='*60}\n")

    if success_count == len(results):
        print("[SUCCESS] All keys are valid!")
    elif success_count > 0:
        print(f"[PARTIAL] {success_count}/{len(results)} keys are valid")
    else:
        print("[FAIL] No valid keys found")


def generate_config(api_keys: List[str], output_file: str = None):
    """生成训练脚本配置"""
    valid_keys = [k for k in api_keys if k.strip()]

    config = f'export USER_API_KEYS="{" ".join(valid_keys)}"'

    if output_file:
        with open(output_file, "w") as f:
            f.write("#!/bin/bash\n\n")
            f.write("# Auto-generated API keys configuration\n")
            f.write(f"# Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(config + "\n")
        print(f"\n[INFO] Configuration saved to: {output_file}")
        print(f"[INFO] Usage: source {output_file}")
    else:
        print(f"\n{'='*60}")
        print("Configuration for train.sh")
        print(f"{'='*60}")
        print(config)
        print(f"{'='*60}\n")


def load_keys_from_file(file_path: str) -> List[str]:
    """从文件加载 API keys（每行一个）"""
    with open(file_path, "r") as f:
        keys = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    return keys


def main():
    parser = argparse.ArgumentParser(
        description="API Keys 管理和测试工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 测试多个 keys
  python manage_api_keys.py --test --keys key1 key2 key3 key4

  # 从文件加载 keys 并测试
  python manage_api_keys.py --test --keys-file keys.txt

  # 生成配置文件
  python manage_api_keys.py --generate --keys key1 key2 key3 --output config.sh

  # 测试并生成配置
  python manage_api_keys.py --test --generate --keys key1 key2 key3
        """
    )

    parser.add_argument(
        "--test",
        action="store_true",
        help="测试 API keys 是否有效"
    )

    parser.add_argument(
        "--generate",
        action="store_true",
        help="生成训练脚本配置"
    )

    parser.add_argument(
        "--keys",
        nargs="+",
        help="API keys 列表（空格分隔）"
    )

    parser.add_argument(
        "--keys-file",
        type=str,
        help="从文件加载 API keys（每行一个）"
    )

    parser.add_argument(
        "--api-base",
        type=str,
        default="https://cloud.zidongtaichu.com/maas/v1",
        help="API base URL"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="gpt_oss_120b",
        help="Model name"
    )

    parser.add_argument(
        "--output",
        type=str,
        help="输出配置文件路径"
    )

    args = parser.parse_args()

    # 加载 API keys
    if args.keys_file:
        try:
            api_keys = load_keys_from_file(args.keys_file)
            print(f"[INFO] Loaded {len(api_keys)} keys from {args.keys_file}")
        except Exception as e:
            print(f"[ERROR] Failed to load keys from file: {e}")
            sys.exit(1)
    elif args.keys:
        api_keys = args.keys
    else:
        print("[ERROR] Please provide API keys using --keys or --keys-file")
        parser.print_help()
        sys.exit(1)

    if not api_keys:
        print("[ERROR] No API keys provided")
        sys.exit(1)

    # 测试 keys
    if args.test:
        results = test_all_keys(args.api_base, api_keys, args.model)
        print_summary(results)

        # 只保留有效的 keys
        valid_keys = [
            api_keys[i] for i, r in enumerate(results)
            if r["status"] == "success"
        ]

        if not valid_keys:
            print("[ERROR] No valid keys found. Cannot generate configuration.")
            sys.exit(1)

        api_keys = valid_keys

    # 生成配置
    if args.generate:
        generate_config(api_keys, args.output)

    # 如果既不测试也不生成，显示帮助
    if not args.test and not args.generate:
        parser.print_help()


if __name__ == "__main__":
    main()
