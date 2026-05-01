#!/usr/bin/env python3
"""Generate the Qwen3.5 benchmark summary image.

This keeps the original light-card visual style while making the chart
reproducible from the local benchmark results JSONL.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class BenchRow:
    library: str
    quant: str
    kv_cache: str
    batch: int
    case: str
    prompt: str
    value: float | None
    status: str


COLORS: dict[str, tuple[int, int, int]] = {
    "llamacpp": (49, 129, 120),
    "exllamav3": (232, 82, 43),
    "transformers": (105, 86, 222),
    "vllm": (45, 154, 211),
    "lmdeploy": (244, 166, 54),
    "tensorrt-llm": (113, 186, 0),
    "sglang": (86, 126, 230),
    "mlc-llm": (64, 173, 116),
    "tgi": (229, 122, 58),
    "lightllm": (205, 78, 128),
    "deepspeed-mii": (105, 113, 128),
}

GRAY = (181, 179, 172)
BG = (247, 246, 242)
INK = (34, 40, 47)
MUTED = (87, 99, 114)
LINE = (219, 216, 207)
WHITE = (255, 255, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/qwen35_9b_results_warmup.jsonl"),
        help="JSONL file produced by bench_qwen35.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/qwen35_benchmark_summary.png"),
    )
    return parser.parse_args()


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def parse_system(readme: str) -> dict[str, str]:
    system: dict[str, str] = {}
    in_system = False
    for line in readme.splitlines():
        if line.strip() == "System:":
            in_system = True
            continue
        if in_system and not line.startswith("- "):
            break
        if in_system and ":" in line:
            key, value = line[2:].split(":", 1)
            system[key.strip()] = value.strip()
    return system


def parse_versions(readme: str) -> dict[str, str]:
    lines = readme.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("| Library | Version |"))
    except StopIteration:
        return {}

    versions: dict[str, str] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2:
            versions[cells[0]] = cells[1]
    return versions


def parse_readme_rows(readme: str) -> list[BenchRow]:
    lines = readme.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("| Library | Quant |"))
    except StopIteration:
        return []
    rows: list[BenchRow] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 11:
            continue
        library, quant, kv, batch, case, prompt, _gen, decode, *_rest = cells
        try:
            value = float(decode) if decode else None
        except ValueError:
            value = None
        rows.append(
            BenchRow(
                library=library,
                quant=quant,
                kv_cache=kv,
                batch=int(batch),
                case=case,
                prompt=prompt,
                value=value,
                status="ok" if value is not None else prompt.lower(),
            )
        )
    return rows


DECODE_KEYS = (
    "decode_tok_s_from_server",
    "decode_tok_s_internal",
    "decode_tok_s_metrics_window",
    "decode_tok_s_stream_window",
)


def classify_error_status(entry: dict[str, object]) -> str:
    error = str(entry.get("error") or "").lower()
    if "oom" in error or "out of memory" in error or "cuda out of memory" in error:
        return "oom"
    return "unsupported"


def parse_results_rows(results_path: Path) -> list[BenchRow]:
    rows: list[BenchRow] = []
    for line_no, line in enumerate(results_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{results_path}:{line_no}: invalid JSONL row: {exc}") from exc

        value = None
        for key in DECODE_KEYS:
            raw_value = entry.get(key)
            if raw_value is not None:
                value = float(raw_value)
                break

        status = str(entry.get("status") or "")
        if value is not None:
            chart_status = "ok"
        elif status == "error":
            chart_status = classify_error_status(entry)
        else:
            chart_status = status or "unsupported"

        prompt: str
        if value is not None and entry.get("actual_prompt_tokens_total") is not None:
            prompt = str(entry["actual_prompt_tokens_total"])
        elif chart_status == "oom":
            prompt = "OOM"
        else:
            prompt = "unsupported"

        rows.append(
            BenchRow(
                library=str(entry["library"]),
                quant=str(entry["quant"]),
                kv_cache=str(entry.get("kv_cache") or "auto"),
                batch=int(entry["batch"]),
                case=str(entry["case"]),
                prompt=prompt,
                value=value,
                status=chart_status,
            )
        )
    return rows


def row_key(row: BenchRow) -> tuple[str, str, str, int, str]:
    return (row.library, row.quant, row.kv_cache, row.batch, row.case)


def prefer_row(old: BenchRow | None, new: BenchRow) -> BenchRow:
    if old is None:
        return new
    if old.value is None and new.value is not None:
        return new
    if old.value is not None and new.value is None:
        return old
    return new


def dedupe_rows(rows: list[BenchRow]) -> dict[tuple[str, str, str, int, str], BenchRow]:
    deduped: dict[tuple[str, str, str, int, str], BenchRow] = {}
    for row in rows:
        key = row_key(row)
        deduped[key] = prefer_row(deduped.get(key), row)
    return deduped


def merge_rows(readme_rows: list[BenchRow], result_rows: list[BenchRow]) -> list[BenchRow]:
    """Use README rows as the chart manifest, with metrics refreshed from JSONL.

    Some failed probes, such as architecture-specific quantization attempts, did
    not go through the benchmark harness. Keeping the README rows as a manifest
    preserves those unsupported entries while still sourcing measured values from
    the committed raw results.
    """

    result_by_key = dedupe_rows(result_rows)
    if not readme_rows:
        return list(result_by_key.values())

    merged: list[BenchRow] = []
    for manifest_row in readme_rows:
        result_row = result_by_key.get(row_key(manifest_row))
        if result_row is not None and result_row.value is not None:
            merged.append(result_row)
        else:
            merged.append(manifest_row)
    return merged


class Chart:
    def __init__(self, rows: list[BenchRow], system: dict[str, str], versions: dict[str, str]):
        self.rows = rows
        self.system = system
        self.versions = versions

        self.f_title = load_font(58, True)
        self.f_card_label = load_font(17)
        self.f_card_value = load_font(20)
        self.f_legend = load_font(17)
        self.f_panel_title = load_font(30, True)
        self.f_row = load_font(17)
        self.f_row_bold = load_font(17, True)
        self.f_small = load_font(15)
        self.f_axis = load_font(14)

        self.width = 2200
        self.margin = 74
        self.header_h = 112
        self.env_h = 118
        self.legend_h = 112
        self.gap = 34
        self.panel_w = (self.width - 2 * self.margin - 24) // 2
        self.row_h = 31
        self.panel_header_h = 84
        self.panel_footer_h = 38
        self.cases = [
            (1, "first_1k", "Batch 1, first 1k"),
            (1, "after_15k_cache", "Batch 1, 1k after 15k in cache"),
            (10, "first_1k", "Batch 10, first 1k"),
            (10, "after_15k_cache", "Batch 10, 1k after 15k in cache"),
        ]
        self.max_rows = max(
            sum(1 for row in rows if row.batch == batch and row.case == case)
            for batch, case, _title in self.cases
        )
        self.panel_h = self.panel_header_h + self.max_rows * self.row_h + self.panel_footer_h
        self.height = (
            self.margin
            + self.header_h
            + self.env_h
            + self.legend_h
            + self.gap
            + 2 * self.panel_h
            + self.gap
            + self.margin
        )

        self.img = Image.new("RGB", (self.width, self.height), BG)
        self.draw = ImageDraw.Draw(self.img)

    def text_size(self, text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
        box = self.draw.textbbox((0, 0), text, font=font)
        return box[2] - box[0], box[3] - box[1]

    def truncate(self, text: str, font: ImageFont.ImageFont, max_w: int) -> str:
        if self.text_size(text, font)[0] <= max_w:
            return text
        ellipsis = "..."
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.text_size(text[:mid] + ellipsis, font)[0] <= max_w:
                lo = mid + 1
            else:
                hi = mid
        return text[: max(0, lo - 1)] + ellipsis

    def rounded_rect(
        self,
        xy: tuple[float, float, float, float],
        radius: int,
        fill: tuple[int, int, int],
        outline: tuple[int, int, int] | None = None,
        width: int = 1,
    ) -> None:
        self.draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)

    def render(self) -> Image.Image:
        y = self.margin - 18
        self.draw.text((self.margin, y), "Qwen3.5 9B Inference Benchmark", font=self.f_title, fill=INK)
        y += self.header_h
        self.draw_env_strip(y)
        y += self.env_h
        y = self.draw_legend(y + 26)

        px1 = self.margin
        px2 = self.margin + self.panel_w + 24
        py1 = y
        self.draw_panel(px1, py1, *self.cases[0])
        self.draw_panel(px2, py1, *self.cases[1])
        py2 = py1 + self.panel_h + self.gap
        self.draw_panel(px1, py2, *self.cases[2])
        self.draw_panel(px2, py2, *self.cases[3])
        return self.img

    def draw_env_strip(self, y: int) -> None:
        strip = (self.margin, y, self.width - self.margin, y + self.env_h)
        self.rounded_rect(strip, 18, WHITE, LINE, 1)
        gpu = self.system.get("GPU", "RTX 3090 24 GB").replace("NVIDIA GeForce ", "")
        os_name = self.system.get("OS", "Ubuntu 24.04.4 LTS").split(" (", 1)[0]
        cuda = self.system.get("CUDA reported by NVIDIA-SMI", "13.2")
        vllm_version = self.versions.get("vLLM", "0.20.0").replace("vllm ", "")
        lmdeploy_version = self.versions.get("LMDeploy", "0.12.3").replace("lmdeploy ", "")
        items = [
            ("GPU", gpu),
            ("Driver", self.system.get("NVIDIA driver", "595.58.03")),
            ("CUDA", cuda),
            ("OS", os_name),
            ("vLLM", vllm_version),
            ("LMDeploy", lmdeploy_version),
        ]
        col_w = (self.width - 2 * self.margin) / len(items)
        for idx, (key, value) in enumerate(items):
            x = self.margin + idx * col_w
            if idx:
                self.draw.line((x, y + 22, x, y + self.env_h - 22), fill=LINE, width=2)
            self.draw.text((x + 24, y + 25), key, font=self.f_card_label, fill=MUTED)
            fitted = self.truncate(value, self.f_card_value, int(col_w) - 48)
            self.draw.text((x + 24, y + 60), fitted, font=self.f_card_value, fill=INK)

    def draw_legend(self, y: int) -> int:
        legend_items: list[tuple[str, tuple[int, int, int] | None]] = [("Color by library", None)]
        for library in dict.fromkeys(row.library for row in self.rows):
            legend_items.append((library, COLORS.get(library, GRAY)))
        legend_items.append(("OOM / unsupported", GRAY))

        x = self.margin
        line_h = 38
        max_x = self.width - self.margin
        for label, color in legend_items:
            item_w = 162 if color is None else self.text_size(label, self.f_legend)[0] + 112
            if color is not None and x + item_w > max_x:
                y += line_h
                x = self.margin
            if color is None:
                self.draw.text((x, y + 7), label, font=self.f_legend, fill=MUTED)
                x += item_w
                continue
            self.draw.rounded_rectangle((x, y + 6, x + 25, y + 31), radius=6, fill=color)
            self.draw.text((x + 36, y + 7), label, font=self.f_legend, fill=INK)
            x += item_w
        return y + self.legend_h

    def draw_panel(self, px: int, py: int, batch: int, case: str, title: str) -> None:
        self.rounded_rect((px, py, px + self.panel_w, py + self.panel_h), 18, WHITE, LINE, 1)
        self.draw.text((px + 28, py + 24), title, font=self.f_panel_title, fill=INK)

        panel_rows = [row for row in self.rows if row.batch == batch and row.case == case]
        panel_rows.sort(key=lambda row: (row.value is None, -(row.value or -1)))
        measured = [row for row in panel_rows if row.value is not None]
        max_v = max((row.value for row in measured if row.value is not None), default=1.0)

        label_w = 278
        bar_x = px + 28 + label_w
        bar_max_w = self.panel_w - label_w - 150
        row_y = py + self.panel_header_h

        for frac in [0.25, 0.5, 0.75, 1.0]:
            gx = bar_x + int(bar_max_w * frac)
            self.draw.line((gx, row_y - 8, gx, py + self.panel_h - self.panel_footer_h - 8), fill=(232, 229, 221), width=1)

        for row in panel_rows:
            label = self.truncate(f"{row.library} {row.quant}", self.f_row, label_w - 8)
            color = COLORS.get(row.library, (120, 120, 120)) if row.value is not None else GRAY
            self.draw.text(
                (px + 26, row_y + 5),
                label,
                font=self.f_row,
                fill=INK if row.value is not None else MUTED,
            )
            if row.value is not None:
                bw = max(5, int((row.value / max_v) * bar_max_w))
                self.draw.rounded_rectangle((bar_x, row_y + 5, bar_x + bw, row_y + 25), radius=6, fill=color)
                self.draw.text((bar_x + bw + 8, row_y + 3), f"{row.value:.1f}", font=self.f_row_bold, fill=INK)
            else:
                self.draw.rounded_rectangle((bar_x, row_y + 7, bar_x + 118, row_y + 25), radius=6, fill=GRAY)
                status = "OOM" if row.status == "oom" else "unsupported"
                self.draw.text((bar_x + 130, row_y + 4), status, font=self.f_row, fill=MUTED)
            row_y += self.row_h

        foot = f"{len(measured)} measured, {len(panel_rows) - len(measured)} OOM/unsupported"
        self.draw.text((px + 28, py + self.panel_h - 30), foot, font=self.f_small, fill=MUTED)
        self.draw.text((px + self.panel_w - 190, py + self.panel_h - 30), "decode tok/s", font=self.f_axis, fill=MUTED)


def main() -> None:
    args = parse_args()
    readme = args.readme.read_text(encoding="utf-8")
    readme_rows = parse_readme_rows(readme)
    result_rows = parse_results_rows(args.results)
    rows = merge_rows(readme_rows, result_rows)
    chart = Chart(rows=rows, system=parse_system(readme), versions=parse_versions(readme))
    image = chart.render()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"{args.output} {image.width}x{image.height} rows={len(rows)} results={args.results}")


if __name__ == "__main__":
    main()
