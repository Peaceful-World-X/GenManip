#!/usr/bin/env python3
"""Audit EBench evaluation instructions against instructions used by the dataset."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import pickle
import re
from typing import Any
import warnings


AXES = ("background", "instruction", "object", "mix")  # EBench 正式评测的四个泛化轴
TASK_DATASET_MAP = {  # 评测任务目录到数据集任务目录的权威映射
    "mobile_manip/apple_from_shelf": "simple_pnp/task8",
    "mobile_manip/apple_to_fruit_bowl": "simple_pnp/task4",
    "mobile_manip/bookmark_on_book": "simple_pnp/task2",
    "mobile_manip/bottle": "long_horizon/bottle",
    "mobile_manip/bowl_to_plate": "simple_pnp/task10",
    "mobile_manip/detergent": "long_horizon/detergent",
    "mobile_manip/dish": "long_horizon/dish",
    "mobile_manip/dishwasher": "long_horizon/dishwasher",
    "mobile_manip/fruit": "long_horizon/fruit",
    "mobile_manip/make_sandwich": "long_horizon/make_sandwich",
    "mobile_manip/microwave": "long_horizon/microwave",
    "mobile_manip/pen": "long_horizon/pen",
    "mobile_manip/perfume_to_cosmetics_rack": "simple_pnp/task6",
    "mobile_manip/remote_to_holder": "simple_pnp/task5",
    "mobile_manip/salt_to_spice_rack": "simple_pnp/task7",
    "mobile_manip/shop": "long_horizon/shop",
    "mobile_manip/soap_to_dish": "simple_pnp/task3",
    "mobile_manip/teacup_to_saucer_teapot_to_tray": "simple_pnp/task9",
    "mobile_manip/utensils_to_holder": "simple_pnp/task1",
    "table_top_manip/collect_coffee_beans": "teleop_tasks/collect_coffee_beans",
    "table_top_manip/flip_cup_collect_cookies": "teleop_tasks/flip_cup_collect_cookies",
    "table_top_manip/frame_against_pen_holder": "teleop_tasks/frame_against_pen_holder",
    "table_top_manip/install_gear": "teleop_tasks/install_gear",
    "table_top_manip/peg_in_hole": "teleop_tasks/peg_in_hole",
    "table_top_manip/put_glass_in_glassbox": "teleop_tasks/put_glass_in_glassbox",
    "table_top_manip/tighten_nut": "teleop_tasks/tighten_nut",
}
CSV_FIELDS = (  # 命令对 CSV 的固定字段顺序
    "eval_task",
    "dataset_task",
    "axis",
    "dataset_seen",
    "dataset_exact_seen",
    "eval_instruction",
    "nearest_dataset_instruction",
    "similarity",
    "seed_count",
    "seeds",
    "example_meta_path",
)
UNSEEN_COMMAND_FIELDS = (  # 去重后未见命令对 CSV 的固定字段顺序
    "eval_task",
    "dataset_task",
    "axes",
    "nearest_dataset_instruction",
    "eval_instruction",
    "similarity",
    "instruction_seeds",
    "mix_seeds",
    "seed_count",
    "example_meta_path",
)


@dataclass(frozen=True)
class AuditPaths:
    dataset_root: Path
    eval_root: Path
    output_dir: Path


class InstructionAudit:
    """Extract and compare instructions from the released dataset and test assets."""

    # 初始化审计所需路径
    def __init__(self, paths: AuditPaths):
        self.paths = paths
        self.dataset_instructions: dict[str, list[str]] = {}
        self.dataset_counts: dict[str, dict[str, int]] = {}

    # 规范化大小写、标点和连续空白
    @staticmethod
    def normalize(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    # 逐行读取 JSONL 文件
    @staticmethod
    def load_jsonl(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    # 读取数据集任务中实际被 episode 使用的全部指令
    def load_dataset(self) -> None:
        for dataset_task in TASK_DATASET_MAP.values():
            meta_dir = self.paths.dataset_root / dataset_task / "meta"
            task_rows = self.load_jsonl(meta_dir / "tasks.jsonl")
            episode_rows = self.load_jsonl(meta_dir / "episodes.jsonl")

            counts: dict[str, int] = {}
            for episode in episode_rows:
                for instruction in episode["tasks"]:
                    counts[instruction] = counts.get(instruction, 0) + 1

            metadata_order = [str(row["task"]) for row in task_rows]
            instructions = [text for text in metadata_order if text in counts]
            instructions.extend(text for text in counts if text not in instructions)
            if set(metadata_order) != set(counts):
                raise ValueError(
                    f"Dataset task metadata/episode instructions differ for {dataset_task}: "
                    f"metadata={metadata_order}, episodes={list(counts)}"
                )
            self.dataset_instructions[dataset_task] = instructions
            self.dataset_counts[dataset_task] = counts

    # 从评测元数据中读取泛化轴标签
    @staticmethod
    def eval_axis(meta: dict[str, Any], path: Path) -> str:
        axis = meta.get("type")
        if not isinstance(axis, str):
            info = meta.get("info")
            axis = info.get("type") if isinstance(info, dict) else None
        axis = str(axis).strip().lower()
        if axis not in AXES:
            raise ValueError(f"Unknown generalization axis {axis!r} in {path}")
        return axis

    # 从评测元数据中读取模型实际收到的指令
    @staticmethod
    def eval_instruction(meta: dict[str, Any], path: Path) -> str:
        instruction = meta.get("language_instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            task_data = meta.get("task_data")
            instruction = task_data.get("instruction") if isinstance(task_data, dict) else None
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Missing language instruction in {path}")
        return instruction.strip()

    # 为评测指令选择字面最接近的数据集指令
    def nearest_dataset_instruction(self, dataset_task: str, instruction: str) -> tuple[str, float]:
        normalized = self.normalize(instruction)
        candidates = self.dataset_instructions[dataset_task]
        scores = [
            SequenceMatcher(None, normalized, self.normalize(candidate)).ratio()
            for candidate in candidates
        ]
        best_index = max(range(len(candidates)), key=scores.__getitem__)
        return candidates[best_index], scores[best_index]

    # 全量聚合正式 Test 资产中的命令变体
    def collect_pairs(self) -> tuple[list[dict[str, Any]], dict[str, int]]:
        grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
        task_episode_counts: dict[str, int] = {}

        for eval_task, dataset_task in TASK_DATASET_MAP.items():
            task_root = self.paths.eval_root / eval_task
            meta_paths = sorted(task_root.glob("[0-9][0-9][0-9]/meta_info.pkl"))
            expected_count = 45 if eval_task.endswith(("/make_sandwich", "/microwave")) else 60
            if len(meta_paths) != expected_count:
                raise ValueError(
                    f"Expected {expected_count} test assets for {eval_task}, found {len(meta_paths)}"
                )
            task_episode_counts[eval_task] = len(meta_paths)

            for meta_path in meta_paths:
                with meta_path.open("rb") as file:
                    meta = pickle.load(file)
                axis = self.eval_axis(meta, meta_path)
                instruction = self.eval_instruction(meta, meta_path)
                key = (eval_task, axis, instruction)
                entry = grouped.setdefault(
                    key,
                    {
                        "eval_task": eval_task,
                        "dataset_task": dataset_task,
                        "axis": axis,
                        "eval_instruction": instruction,
                        "seeds": [],
                        "example_meta_path": str(meta_path),
                    },
                )
                entry["seeds"].append(meta_path.parent.name)

        rows: list[dict[str, Any]] = []
        for entry in grouped.values():
            dataset_task = entry["dataset_task"]
            instruction = entry["eval_instruction"]
            dataset_values = self.dataset_instructions[dataset_task]
            dataset_norms = {self.normalize(value) for value in dataset_values}
            nearest, similarity = self.nearest_dataset_instruction(dataset_task, instruction)
            seeds = sorted(entry["seeds"])
            rows.append(
                {
                    **entry,
                    "dataset_seen": self.normalize(instruction) in dataset_norms,
                    "dataset_exact_seen": instruction in dataset_values,
                    "nearest_dataset_instruction": nearest,
                    "similarity": round(similarity, 4),
                    "seed_count": len(seeds),
                    "seeds": seeds,
                }
            )

        rows.sort(key=lambda row: (row["eval_task"], AXES.index(row["axis"]), row["eval_instruction"]))
        return rows, task_episode_counts

    # 合并 Instruction 和 Mix 中重复出现的未见命令
    @staticmethod
    def merge_unseen_commands(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        merged: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            if row["dataset_seen"]:
                continue
            key = (row["eval_task"], row["eval_instruction"])
            entry = merged.setdefault(
                key,
                {
                    "eval_task": row["eval_task"],
                    "dataset_task": row["dataset_task"],
                    "eval_instruction": row["eval_instruction"],
                    "nearest_dataset_instruction": row["nearest_dataset_instruction"],
                    "similarity": row["similarity"],
                    "axes": [],
                    "seeds_by_axis": {},
                    "example_meta_path": row["example_meta_path"],
                },
            )
            entry["axes"].append(row["axis"])
            entry["seeds_by_axis"][row["axis"]] = row["seeds"]

        commands = list(merged.values())
        for command in commands:
            command["axes"] = sorted(set(command["axes"]), key=AXES.index)
            command["seed_count"] = sum(
                len(seeds) for seeds in command["seeds_by_axis"].values()
            )
        commands.sort(key=lambda row: (row["eval_task"], row["eval_instruction"]))
        return commands

    # 汇总任务、episode 和命令变体统计
    @staticmethod
    def build_summary(
        rows: list[dict[str, Any]],
        unseen_commands: list[dict[str, Any]],
        task_episode_counts: dict[str, int],
    ) -> dict[str, Any]:
        axis_summary: dict[str, dict[str, int]] = {}
        for axis in AXES:
            axis_rows = [row for row in rows if row["axis"] == axis]
            axis_summary[axis] = {
                "episodes": sum(row["seed_count"] for row in axis_rows),
                "instruction_variants": len(axis_rows),
                "dataset_seen_variants": sum(bool(row["dataset_seen"]) for row in axis_rows),
                "dataset_unseen_variants": sum(not row["dataset_seen"] for row in axis_rows),
                "dataset_unseen_episodes": sum(
                    row["seed_count"] for row in axis_rows if not row["dataset_seen"]
                ),
            }
        unseen_rows = [row for row in rows if not row["dataset_seen"]]
        return {
            "task_count": len(task_episode_counts),
            "test_episode_count": sum(task_episode_counts.values()),
            "instruction_variant_count": len(rows),
            "dataset_unseen_axis_variant_count": len(unseen_rows),
            "dataset_unseen_command_pair_count": len(unseen_commands),
            "dataset_unseen_episode_count": sum(row["seed_count"] for row in unseen_rows),
            "tasks_with_dataset_unseen_instructions": sorted(
                {row["eval_task"] for row in unseen_rows}
            ),
            "axis_summary": axis_summary,
            "task_episode_counts": task_episode_counts,
        }

    # 转换一行数据为 CSV 可写格式
    @staticmethod
    def csv_row(row: dict[str, Any]) -> dict[str, Any]:
        return {
            field: ",".join(row[field]) if field == "seeds" else row[field]
            for field in CSV_FIELDS
        }

    # 写入完整 CSV 或仅未见命令对 CSV
    def write_csv(self, path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(self.csv_row(row) for row in rows)

    # 写入跨泛化轴去重后的未见命令对
    @staticmethod
    def write_unseen_command_csv(path: Path, commands: list[dict[str, Any]]) -> None:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=UNSEEN_COMMAND_FIELDS)
            writer.writeheader()
            for command in commands:
                seeds_by_axis = command["seeds_by_axis"]
                writer.writerow(
                    {
                        "eval_task": command["eval_task"],
                        "dataset_task": command["dataset_task"],
                        "axes": ",".join(command["axes"]),
                        "nearest_dataset_instruction": command["nearest_dataset_instruction"],
                        "eval_instruction": command["eval_instruction"],
                        "similarity": command["similarity"],
                        "instruction_seeds": ",".join(seeds_by_axis.get("instruction", [])),
                        "mix_seeds": ",".join(seeds_by_axis.get("mix", [])),
                        "seed_count": command["seed_count"],
                        "example_meta_path": command["example_meta_path"],
                    }
                )

    # 生成 Markdown 表格中的安全文本
    @staticmethod
    def markdown_text(text: str) -> str:
        return text.replace("|", "\\|").replace("\n", " ")

    # 生成中文审计报告
    def markdown_report(
        self,
        rows: list[dict[str, Any]],
        unseen_commands: list[dict[str, Any]],
        summary: dict[str, Any],
    ) -> str:
        axis_summary = summary["axis_summary"]
        instruction = axis_summary["instruction"]
        lines = [
            "# EBench 指令泛化资产审计",
            "",
            "## 核心结论",
            "",
            f"- 正式 Test 资产共 {summary['test_episode_count']} 个 episode，覆盖 {summary['task_count']} 个任务。",
            f"- 名义 Instruction 轴包含 {instruction['instruction_variants']} 个不同命令变体；其中 "
            f"{instruction['dataset_unseen_variants']} 个未在发布数据集 episode 中出现，"
            f"{instruction['dataset_seen_variants']} 个已经出现。",
            f"- 这 {instruction['dataset_unseen_variants']} 个未见命令原样复用于 Mix 轴，因此 "
            f"{summary['dataset_unseen_axis_variant_count']} 条逐轴差异实际对应 "
            f"{summary['dataset_unseen_command_pair_count']} 个不重复命令对，影响 "
            f"{summary['dataset_unseen_episode_count']} 个评测 episode。",
            "- Background 和 Object 轴没有数据集未见指令；语言变化只出现在 Instruction 和 Mix。",
            "- `dataset_seen` 使用忽略大小写、标点和连续空白后的精确比较；不是语义相似度猜测。",
            "- `nearest_dataset_instruction` 仅用于给未见命令寻找可读命令对，按标准库 "
            "`SequenceMatcher` 的字面相似度选择。",
            "",
            "## 论文口径与资产事实",
            "",
            "- 论文 `sections/benchmark.tex:69` 将 Instruction 定义为保持操作目标不变的自然语言改写。",
            "- 论文 `sections/benchmark.tex:72` 声称训练与测试 instruction paraphrase 池在资产层面互斥。",
            "- 当前发布资产并未完全满足后一条：Instruction 轴 78 个变体中有 9 个已经出现在发布数据集 "
            "episode，只有 69 个构成严格的数据集未见措辞。",
            "- `scripts/ebench_eval_client_offline.py` 不生成或改写指令，只把 EvalServer 返回的 "
            "`obs.instruction` 原样送入 OpenPI 的 `prompt` 或 GigaBrain 的 `task`。",
            "",
            "## 指令泛化内容",
            "",
            "- 动词或短语替换：`place -> set`、`put -> transfer`、`turn -> rotate`。",
            "- 量词与单复数变化：`all the bottles -> every bottle`。",
            "- 介词和空间表达变化：`to -> into`、`in -> inside`、`on top -> onto`。",
            "- 多子目标重排：例如 dish 任务把 spoon 子目标移到 dishes 子目标之前。",
            "- 程度、方式或终止条件补充：`directly`、`carefully`、`until it is heated`、`to secure it`。",
            "- 名词短语压缩：`picture frame -> frame`、`coffee beans -> beans`、"
            "`remote control -> remote`。",
            "- 少数改写不只是表层同义替换；例如 bowl 任务把 `stack it on the plate` 改成 "
            "`place/set it on the plate`，会弱化原句的 stack 动作约束，解释该轴结果时应单独留意。",
            "",
            "## 按泛化轴统计",
            "",
            "| 轴 | Episodes | 命令变体 | 数据集已见 | 数据集未见 | 未见指令 Episodes |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for axis in AXES:
            item = axis_summary[axis]
            lines.append(
                f"| {axis} | {item['episodes']} | {item['instruction_variants']} | "
                f"{item['dataset_seen_variants']} | {item['dataset_unseen_variants']} | "
                f"{item['dataset_unseen_episodes']} |"
            )

        lines.extend(
            [
                "",
                "## 数据集未见命令对",
                "",
                "以下每条评测指令同时用于 Instruction 与 Mix；两列 seed 分别列出所在资产。",
                "",
                "| 任务 | 数据集最近指令 | 评测指令 | Instruction seeds | Mix seeds |",
                "|---|---|---|---|---|",
            ]
        )
        for command in unseen_commands:
            seeds_by_axis = command["seeds_by_axis"]
            lines.append(
                f"| `{command['eval_task']}` | "
                f"{self.markdown_text(command['nearest_dataset_instruction'])} | "
                f"{self.markdown_text(command['eval_instruction'])} | "
                f"{','.join(seeds_by_axis.get('instruction', []))} | "
                f"{','.join(seeds_by_axis.get('mix', []))} |"
            )

        seen_instruction_rows = [
            row for row in rows if row["axis"] == "instruction" and row["dataset_seen"]
        ]
        lines.extend(
            [
                "",
                "## Instruction 轴中的数据集已见指令",
                "",
                "| 任务 | 评测指令 | Seeds |",
                "|---|---|---|",
            ]
        )
        for row in seen_instruction_rows:
            lines.append(
                f"| `{row['eval_task']}` | {self.markdown_text(row['eval_instruction'])} | "
                f"{','.join(row['seeds'])} |"
            )

        lines.extend(
            [
                "",
                "## 证据边界",
                "",
                "- 数据集侧以每个任务 `meta/episodes.jsonl` 的 `tasks` 字段为准，并校验其集合与 "
                "`meta/tasks.jsonl` 一致。",
                "- 评测侧以正式任务目录下每个 seed 的 `meta_info.pkl.language_instruction` 和顶层 "
                "`type` 为准；没有按 seed 区间猜测泛化轴。",
                "- `unseen_command_pairs.csv` 是最终去重命令对；`all_instruction_pairs.csv` 保留全部 "
                "已见/未见逐轴变体；`unseen_instruction_pairs.csv` 保留未见逐轴变体。",
                "",
            ]
        )
        return "\n".join(lines)

    # 执行审计并写出全部结果文件
    def run(self) -> None:
        warnings.filterwarnings(
            "ignore",
            message=r"numpy\.core\.numeric is deprecated.*",
            category=DeprecationWarning,
        )
        self.load_dataset()
        rows, task_episode_counts = self.collect_pairs()
        unseen_commands = self.merge_unseen_commands(rows)
        summary = self.build_summary(rows, unseen_commands, task_episode_counts)
        unseen_rows = [row for row in rows if not row["dataset_seen"]]

        self.paths.output_dir.mkdir(parents=True, exist_ok=True)
        self.write_csv(self.paths.output_dir / "all_instruction_pairs.csv", rows)
        self.write_csv(self.paths.output_dir / "unseen_instruction_pairs.csv", unseen_rows)
        self.write_unseen_command_csv(
            self.paths.output_dir / "unseen_command_pairs.csv", unseen_commands
        )
        (self.paths.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        )
        (self.paths.output_dir / "report.md").write_text(
            self.markdown_report(rows, unseen_commands, summary)
        )

        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Wrote audit outputs to {self.paths.output_dir}")


# 解析命令行路径参数
def parse_args() -> argparse.Namespace:
    genmanip_root = Path(__file__).resolve().parents[1]
    workspace_root = genmanip_root.parents[1]
    parser = argparse.ArgumentParser(
        description="Compare EBench formal test instructions with released dataset instructions."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=workspace_root / ".shared/data/EBench-Dataset",
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=genmanip_root / "saved/tasks/ebench",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=genmanip_root / "saved/instruction_audit",
    )
    return parser.parse_args()


# 运行 EBench 指令泛化审计
def main() -> int:
    args = parse_args()
    audit = InstructionAudit(
        AuditPaths(
            dataset_root=args.dataset_root.resolve(),
            eval_root=args.eval_root.resolve(),
            output_dir=args.output_dir.resolve(),
        )
    )
    audit.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
