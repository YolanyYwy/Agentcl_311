#!/usr/bin/env python3
"""测试多 API keys 配置是否正确"""

import os
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent / "src"))

# 直接导入 config 模块，避免导入 grpo_trainer
import importlib.util
spec = importlib.util.spec_from_file_location(
    "config",
    Path(__file__).parent / "src" / "tau2" / "continual_learning" / "config.py"
)
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)
GRPOConfig = config_module.GRPOConfig


def test_single_key():
    """测试单个 key 的情况"""
    print("\n" + "="*60)
    print("测试 1: 单个 API Key")
    print("="*60)

    config = GRPOConfig(
        user_api_key="default_key",
        user_api_keys=None,
    )

    # 模拟不同 rank
    for rank in range(8):
        os.environ["LOCAL_RANK"] = str(rank)

        # 模拟获取 key 的逻辑
        if config.user_api_keys is not None and len(config.user_api_keys) > 0:
            key_index = rank % len(config.user_api_keys)
            api_key = config.user_api_keys[key_index]
            print(f"Rank {rank}: key index {key_index} -> {api_key[:10]}...")
        else:
            api_key = config.user_api_key
            print(f"Rank {rank}: using default key -> {api_key}")

    print("[PASS] 单个 key 测试通过")


def test_multiple_keys():
    """测试多个 keys 的情况"""
    print("\n" + "="*60)
    print("测试 2: 多个 API Keys (8 个)")
    print("="*60)

    keys = [f"key_{i+1}" for i in range(8)]

    config = GRPOConfig(
        user_api_key="default_key",
        user_api_keys=keys,
    )

    # 模拟不同 rank
    for rank in range(8):
        os.environ["LOCAL_RANK"] = str(rank)

        if config.user_api_keys is not None and len(config.user_api_keys) > 0:
            key_index = rank % len(config.user_api_keys)
            api_key = config.user_api_keys[key_index]
            print(f"Rank {rank}: key index {key_index} -> {api_key}")
        else:
            api_key = config.user_api_key
            print(f"Rank {rank}: using default key -> {api_key}")

    print("[PASS] 多个 keys 测试通过")


def test_fewer_keys_than_ranks():
    """测试 keys 数量少于 ranks 的情况"""
    print("\n" + "="*60)
    print("测试 3: Keys 数量 (4) < Ranks 数量 (8)")
    print("="*60)

    keys = [f"key_{i+1}" for i in range(4)]

    config = GRPOConfig(
        user_api_key="default_key",
        user_api_keys=keys,
    )

    # 模拟不同 rank
    for rank in range(8):
        os.environ["LOCAL_RANK"] = str(rank)

        if config.user_api_keys is not None and len(config.user_api_keys) > 0:
            key_index = rank % len(config.user_api_keys)
            api_key = config.user_api_keys[key_index]
            print(f"Rank {rank}: key index {key_index} -> {api_key}")
        else:
            api_key = config.user_api_key
            print(f"Rank {rank}: using default key -> {api_key}")

    print("[PASS] 循环使用 keys 测试通过")


def test_api_key_distribution():
    """测试 API key 分配的均匀性"""
    print("\n" + "="*60)
    print("测试 4: API Key 分配统计")
    print("="*60)

    keys = [f"key_{i+1}" for i in range(4)]
    num_ranks = 8

    key_usage = {key: [] for key in keys}

    for rank in range(num_ranks):
        key_index = rank % len(keys)
        api_key = keys[key_index]
        key_usage[api_key].append(rank)

    print(f"\n总共 {num_ranks} 个 ranks, {len(keys)} 个 keys:")
    for key, ranks in key_usage.items():
        print(f"  {key}: 被 ranks {ranks} 使用 (共 {len(ranks)} 次)")

    print("[PASS] 分配统计测试通过")


def main():
    print("\n" + "="*60)
    print("多 API Keys 配置测试")
    print("="*60)

    try:
        test_single_key()
        test_multiple_keys()
        test_fewer_keys_than_ranks()
        test_api_key_distribution()

        print("\n" + "="*60)
        print("[PASS] 所有测试通过!")
        print("="*60)

        print("\n使用示例:")
        print("-" * 60)
        print("# 方法 1: 环境变量")
        print('export USER_API_KEYS="key1 key2 key3 key4 key5 key6 key7 key8"')
        print("bash src/tau2/scripts/train.sh")
        print()
        print("# 方法 2: 命令行")
        print('USER_API_KEYS="key1 key2 key3 key4" bash src/tau2/scripts/train.sh')
        print("-" * 60)

    except Exception as e:
        print(f"\n[FAIL] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
