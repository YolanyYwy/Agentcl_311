
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch

from tau2.continual_learning.config import GRPOConfig, set_all_seeds
from tau2.continual_learning.policy_model import PolicyModel
from tau2.continual_learning.data_loader import TaskDataLoader
from tau2.continual_learning.reward_oracle import RewardOracle
from tau2.continual_learning.trajectory_logger import TrajectoryLogger

from AGentCL.registry import registry
from AGentCL.user.user_simulator import GPT41UserSimulator

# 确保 GPT41UserSimulator 已注册
if "gpt41_user_simulator" not in registry.get_users():
    registry.register_user(GPT41UserSimulator, "gpt41_user_simulator")


def main():
    parser = argparse.ArgumentParser(description="复刻 GRPOTrainer 轨迹生成流程（不含训练）")
    parser.add_argument("--model_name_or_path", type=str, default="/home/houzhiyan/Qwen3-4B")
    parser.add_argument("--domain", type=str, default="instore")
    parser.add_argument("--num_samples", type=int, default=2, help="每个 task 生成几条轨迹")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--log_dir", type=str, default="logs/test_zidongtaichu")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()

    set_all_seeds(args.seed)

    print("=" * 60)
    print("  轨迹生成测试 (复刻 GRPOTrainer.train_step)")
    print("=" * 60)

    # ========== 1. 构造 GRPOConfig ==========
    config = GRPOConfig(
        model_name_or_path=args.model_name_or_path,
        model_dtype="bfloat16",
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        user_model="gpt_oss_120b",
        use_local_user_model=False,
        user_model_temperature=0.0,
        user_api_base="https://cloud.zidongtaichu.com/maas/v1",
        user_api_key="vp8ggmuy102xmtpcyf9enr3g",
        seed=args.seed,
        num_samples_per_prompt=args.num_samples,
        task_order=[args.domain],
        log_dir=args.log_dir,
        save_trajectory_logs=True,
        trajectory_log_interval=1,
        verbose=args.verbose,
        # 以下参数不影响轨迹生成，但 GRPOConfig 需要
        batch_size_per_gpu=1,
        num_steps_per_task=1,
        learning_rate=5e-7,
        kl_coef=0.5,
    )

    # ========== 2. 加载模型 (PolicyModel.__init__) ==========
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[1] Loading PolicyModel from {config.model_name_or_path} ...")
    print(f"    Device: {device}")
    policy = PolicyModel(config, device)
    policy.model.eval()
    print(f"    Model loaded.")

    # ========== 3. 加载 tasks (TaskDataLoader) ==========
    print(f"\n[2] Loading tasks for domain='{args.domain}' ...")
    data_loader = TaskDataLoader(config)
    train_tasks = data_loader.get_train_tasks(args.domain)
    print(f"    Found {len(train_tasks)} train tasks.")

    # 取第一个 task
    task = train_tasks[0]
    print(f"    Task ID: {task.id}")
    print(f"    Purpose: {task.description.purpose}")

    # ========== 4. 创建 environment (同 grpo_trainer._create_environment) ==========
    env_constructor = registry.get_env_constructor(args.domain)
    environment = env_constructor()

    # ========== 5. 生成轨迹 (PolicyModel.generate_responses) ==========
    print(f"\n[3] Generating {args.num_samples} trajectories ...")
    trajectories = policy.generate_responses(
        task=task,
        environment=environment,
        num_samples=args.num_samples,
        domain=args.domain,
    )
    print(f"    Got {len(trajectories)} trajectories.")

    # ========== 6. 计算 reward (RewardOracle.compute_reward) ==========
    print(f"\n[4] Computing rewards ...")
    oracle = RewardOracle(evaluation_type="ALL")
    rewards = []
    reward_infos = []

    for traj_idx, traj in enumerate(trajectories):
        reward_info = oracle.compute_reward(
            task=task,
            trajectory=traj,
            domain=args.domain,
            solo_mode=False,
        )
        rewards.append(reward_info.reward)
        reward_infos.append(reward_info)

        term_reason = traj.termination_reason
        if hasattr(term_reason, 'value'):
            term_reason = term_reason.value

        status = "✓" if reward_info.reward > 0.5 else "✗"
        print(f"    [{status}] Sample {traj_idx+1}: reward={reward_info.reward:.3f}, "
              f"termination={term_reason}, messages={len(traj.messages)}")

        if reward_info.reward_breakdown:
            print(f"        Breakdown: {dict(reward_info.reward_breakdown)}")
        if reward_info.action_checks:
            for ac in reward_info.action_checks:
                print(f"        Action: {ac.action.name}({ac.action.arguments}) → match={ac.action_match}")

    mean_reward = sum(rewards) / len(rewards) if rewards else 0
    print(f"\n    Mean reward: {mean_reward:.3f}")

    # ========== 7. 记录轨迹 (TrajectoryLogger.log_trajectory) ==========
    log_dir = Path(args.log_dir) / "trajectory_logs"
    logger = TrajectoryLogger(log_dir=str(log_dir), enabled=True)

    for sample_idx, (traj, reward, reward_info) in enumerate(zip(trajectories, rewards, reward_infos)):
        logger.log_trajectory(
            task=task,
            trajectory=traj,
            reward=reward,
            domain=args.domain,
            step=0,
            sample_idx=sample_idx,
            reward_info=reward_info,
        )

    print(f"\n[5] Trajectories saved to:")
    print(f"    {log_dir}/trajectories.jsonl")
    print(f"    {log_dir}/trajectories_readable.txt")

    # ========== 8. 打印完整轨迹 ==========
    print(f"\n{'=' * 60}")
    print(f"  完整轨迹")
    print(f"{'=' * 60}")

    for traj_idx, traj in enumerate(trajectories):
        print(f"\n--- Trajectory {traj_idx+1} (reward={rewards[traj_idx]:.3f}) ---")
        for msg_idx, msg in enumerate(traj.messages):
            role = getattr(msg, "role", "unknown").upper()
            content = getattr(msg, "content", None)
            tool_calls = getattr(msg, "tool_calls", None)

            print(f"\n[{msg_idx}] {role}")
            if content:
                display = content if len(content) <= 500 else content[:500] + "...(truncated)"
                print(f"    {display}")
            if tool_calls:
                for tc in tool_calls:
                    requestor = getattr(tc, "requestor", "assistant")
                    print(f"    [Tool Call by {requestor}] {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})")
            if role == "TOOL":
                tool_id = getattr(msg, "id", "")
                error = getattr(msg, "error", False)
                print(f"    (id={tool_id}, error={error})")
                if content:
                    display = content if len(content) <= 300 else content[:300] + "..."
                    print(f"    {display}")

    print(f"\n{'=' * 60}")
    print(f"  Done!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
