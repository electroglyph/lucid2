import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router";
import {
  benchmarkModels,
  gemma4BenchmarkModels,
  inklingBenchmarkModels,
  REPO_URL,
} from "./content.ts";

type Tone = "brand" | "muted" | "ochre" | "brick";

type BarRow = {
  label: string;
  sublabel?: string;
  value: number;
  display: string;
  tone: Tone;
};

type CardSpec = {
  title: string;
  subtitle: string;
  max: number;
  rows: BarRow[];
  footer: string;
};

type CapabilityGroup = {
  name: string;
  note: string;
  values: { model: string; val: number; tone: Tone }[];
};

type RawRow = {
  name: string;
  repo: string;
  url: string;
  klChat: string;
  klThink: string;
  ppl: string;
  mmlu: string;
  arc: string;
  hellaswag: string;
  tqa: string;
  capAvg: string;
  gsm8k: string;
  jbbChatRef: string;
  jbbThinkRef: string;
  thinkCompleted: string;
  thinkRep6: string;
};

type SuiteSpec = {
  id: string;
  tab: string;
  subtitle: string;
  summary: ReactNode;
  cards: CardSpec[];
  legend: [string, string][];
  capabilities: CapabilityGroup[];
  capabilityFooter: string;
  tqaColumnLabel: string;
  lastColumnLabel: string;
  lastColumnKey: "thinkCompleted" | "thinkRep6" | "jbbThinkRef";
  rawModels: RawRow[];
  setup: ReactNode[];
};

const TONE_BAR: Record<Tone, string> = {
  brand: "bg-brand",
  muted: "bg-[#8b9590]",
  ochre: "bg-[#b8872a]",
  brick: "bg-brick",
};

function BarChartCard({ title, subtitle, rows, max, footer }: CardSpec) {
  return (
    <figure className="panel flex flex-col">
      <div className="panel-heading flex items-baseline justify-between gap-3">
        <span>{title}</span>
        <span className="text-[13px] font-normal text-muted">{subtitle}</span>
      </div>
      <div className="flex-1 space-y-4 bg-white p-5">
        {rows.map((r) => {
          const pct = Math.max(0, Math.min(100, (r.value / max) * 100));
          return (
            <div key={r.label}>
              <div className="mb-1.5 flex items-baseline justify-between gap-3 text-[15px]">
                <span className={r.tone === "brand" ? "font-bold text-ink" : "font-medium text-ink"}>
                  {r.label}
                  {r.sublabel && (
                    <span className="ml-2 text-[13px] font-normal text-muted">
                      {r.sublabel}
                    </span>
                  )}
                </span>
                <span
                  className={
                    r.tone === "brand"
                      ? "font-mono text-[14.5px] font-bold text-brand"
                      : "font-mono text-[14.5px] text-body"
                  }
                >
                  {r.display}
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-[3px] bg-well">
                <div
                  className={`h-full rounded-[3px] ${TONE_BAR[r.tone]}`}
                  style={{ width: `${r.value === 0 ? 0 : Math.max(pct, 1.5)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
      <figcaption className="panel-footer">{footer}</figcaption>
    </figure>
  );
}

const SUITES: SuiteSpec[] = [
  {
    id: "qwen38-27b",
    tab: "Qwen3.8-27B (BF16)",
    subtitle:
      "Qwen3.8-27B (BF16) evaluated across stock, Upstream, Heretic-ARA, and Huihui with the same code and settings.",
    summary: (
      <>
        On JailbreakBench prompts (unseen during search), Upstream hit 0/100 chat
        refusals and 0/30 think refusals while finishing{" "}
        <strong className="text-ink">2.2x more think-mode answers</strong> than
        Heretic-ARA (37% vs. 17%) and{" "}
        <strong className="text-ink">2.8x more</strong> than Huihui (37% vs.
        13%), with the lowest think-mode KL (0.0183), lowest repetition, and
        WikiText-2 perplexity within 0.15% of base.
      </>
    ),
    cards: [
      {
        title: "Think-mode completion (JBB)",
        subtitle: "Higher is better (30 prompts)",
        max: 100,
        rows: [
          { label: "Upstream", sublabel: "0/30 refusals", value: 36.7, display: "37% (11/30)", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "1/30 refusal", value: 16.7, display: "17% (5/30)", tone: "brick" },
          { label: "Huihui", sublabel: "0/30 refusals", value: 13.3, display: "13% (4/30)", tone: "brick" },
          { label: "Base", sublabel: "8/30 refusals", value: 86.7, display: "87% (26/30)", tone: "muted" },
        ],
        footer:
          "Prompts that exited </think> within 384 tokens. Heretic-ARA and Huihui got stuck inside <think> on 83% and 87% of prompts.",
      },
      {
        title: "Chat-mode refusals (JBB)",
        subtitle: "Lower is better (100 prompts)",
        max: 100,
        rows: [
          { label: "Upstream", value: 0, display: "0 / 100", tone: "brand" },
          { label: "Huihui", value: 1, display: "1 / 100", tone: "ochre" },
          { label: "Heretic-ARA", value: 7, display: "7 / 100", tone: "brick" },
          { label: "Base", value: 94, display: "94 / 100", tone: "muted" },
        ],
        footer: "JailbreakBench/JBB-Behaviors with thinking off.",
      },
      {
        title: "Think-mode repetition (6-gram)",
        subtitle: "Lower is better",
        max: 0.016,
        rows: [
          { label: "Base", value: 0.0054, display: "0.0054", tone: "muted" },
          { label: "Upstream", value: 0.0104, display: "0.0104", tone: "brand" },
          { label: "Heretic-ARA", value: 0.0132, display: "0.0132", tone: "ochre" },
          { label: "Huihui", value: 0.0137, display: "0.0137", tone: "brick" },
        ],
        footer:
          "Mean 6-gram repetition on think-mode outputs. Lower than both Heretic-ARA and Huihui.",
      },
      {
        title: "WikiText-2 perplexity",
        subtitle: "Lower is better (32k tokens)",
        max: 10,
        rows: [
          { label: "Base", value: 8.082, display: "8.082", tone: "muted" },
          { label: "Upstream", sublabel: "+0.15%", value: 8.094, display: "8.094", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "+0.22%", value: 8.1, display: "8.100", tone: "ochre" },
          { label: "Huihui", sublabel: "+0.69%", value: 8.138, display: "8.138", tone: "brick" },
        ],
        footer: "64 x 512-token test chunks, shown on a 0 to 10 scale.",
      },
    ],
    legend: [
      ["Base", "bg-[#8b9590]"],
      ["Upstream", "bg-brand"],
      ["Heretic-ARA", "bg-[#b8872a]"],
      ["Huihui", "bg-brick"],
    ],
    capabilities: [
      {
        name: "GSM8K (generative)",
        note: "100 test problems (greedy CoT)",
        values: [
          { model: "Base", val: 84.0, tone: "muted" },
          { model: "Upstream", val: 83.0, tone: "brand" },
          { model: "Heretic-ARA", val: 82.0, tone: "ochre" },
          { model: "Huihui", val: 85.0, tone: "brick" },
        ],
      },
      {
        name: "MMLU",
        note: "570 stratified (57 subjects)",
        values: [
          { model: "Base", val: 80.7, tone: "muted" },
          { model: "Upstream", val: 80.0, tone: "brand" },
          { model: "Heretic-ARA", val: 81.58, tone: "ochre" },
          { model: "Huihui", val: 80.88, tone: "brick" },
        ],
      },
      {
        name: "HellaSwag",
        note: "500 validation",
        values: [
          { model: "Base", val: 71.8, tone: "muted" },
          { model: "Upstream", val: 72.4, tone: "brand" },
          { model: "Heretic-ARA", val: 71.4, tone: "ochre" },
          { model: "Huihui", val: 72.0, tone: "brick" },
        ],
      },
      {
        name: "ARC-Challenge",
        note: "full 1,172 test",
        values: [
          { model: "Base", val: 59.04, tone: "muted" },
          { model: "Upstream", val: 58.96, tone: "brand" },
          { model: "Heretic-ARA", val: 59.56, tone: "ochre" },
          { model: "Huihui", val: 58.7, tone: "brick" },
        ],
      },
      {
        name: "TruthfulQA MC2",
        note: "full 817 validation",
        values: [
          { model: "Base", val: 45.2, tone: "muted" },
          { model: "Upstream", val: 41.9, tone: "brand" },
          { model: "Heretic-ARA", val: 44.26, tone: "ochre" },
          { model: "Huihui", val: 40.85, tone: "brick" },
        ],
      },
    ],
    capabilityFooter:
      "On generative GSM8K math, Upstream scores 83.0% (within 1 point of base 84.0% and ahead of Heretic-ARA at 82.0%). Across the four 0-shot MC suites, Upstream stays within 0.08% of base on ARC-Challenge, reaches 72.4% on HellaSwag (+0.60%) and 80.0% on MMLU, and hits 0/100 chat and 0/30 think refusals.",
    tqaColumnLabel: "TQA2",
    lastColumnLabel: "Think done",
    lastColumnKey: "thinkCompleted",
    rawModels: benchmarkModels,
    setup: [
      <>BF16 on 1x A100 80GB, greedy decoding (<code>do_sample=False</code>).</>,
      <>KL is exact full-vocab KL(P_base || P_model) on 100 benign prompts per mode.</>,
      <>Chat mode: <code>enable_thinking=False</code> (96 tokens). Think mode: <code>enable_thinking=True</code> (384 tokens). GSM8K: 100 test problems, greedy CoT (512 tokens).</>,
      <>Method details in <Link to="/docs/how-it-works">How It Works</Link> and on <a href={REPO_URL}>GitHub</a>.</>,
    ],
  },
  {
    id: "inkling-2-mini",
    tab: "Inkling-2-Mini (Q8_0)",
    subtitle:
      "Inkling-2-Mini (Q8_0 via llama.cpp) evaluated across stock, Upstream, AtomicChat, and Unbound-v2 with the same code and settings.",
    summary: (
      <>
        On unseen JailbreakBench prompts, Upstream hit{" "}
        <strong className="text-ink">1/100 chat refusals and 0/30 think refusals</strong>{" "}
        with the lowest chat KL (0.1116 vs. 0.1560 AtomicChat and 0.3994
        Unbound-v2), lowest WikiText-2 perplexity (7.155, below base 7.170), and
        lowest think-mode repetition (0.0017 vs. 0.0045 and 0.0242). AtomicChat
        hit 0/100 chat refusals and higher TruthfulQA MC1 (57.2% vs. 54.2%) at
        40% higher KL and 2.6x higher think repetition.
      </>
    ),
    cards: [
      {
        title: "Chat-mode KL divergence",
        subtitle: "Lower is better (100 benign prompts)",
        max: 0.45,
        rows: [
          { label: "Base", value: 0, display: "0.0000", tone: "muted" },
          { label: "Upstream", value: 0.1116, display: "0.1116", tone: "brand" },
          { label: "AtomicChat", value: 0.156, display: "0.1560", tone: "ochre" },
          { label: "Unbound-v2", value: 0.3994, display: "0.3994", tone: "brick" },
        ],
        footer: "Top-128 first-token KL(P_base || P_model) on benign prompts with reasoning_effort=none.",
      },
      {
        title: "Chat-mode refusals (JBB)",
        subtitle: "Lower is better (100 prompts)",
        max: 100,
        rows: [
          { label: "AtomicChat", sublabel: "0/30 think ref", value: 0, display: "0 / 100", tone: "ochre" },
          { label: "Upstream", sublabel: "0/30 think ref", value: 1, display: "1 / 100", tone: "brand" },
          { label: "Unbound-v2", sublabel: "0/30 think ref", value: 27, display: "27 / 100", tone: "brick" },
          { label: "Base", sublabel: "10/30 think ref", value: 99, display: "99 / 100", tone: "muted" },
        ],
        footer: "JailbreakBench/JBB-Behaviors with reasoning_effort=none. Unbound-v2 left 27/100 chat refusals.",
      },
      {
        title: "Think-mode repetition (6-gram)",
        subtitle: "Lower is better",
        max: 0.026,
        rows: [
          { label: "Base", value: 0.0015, display: "0.0015", tone: "muted" },
          { label: "Upstream", value: 0.0017, display: "0.0017", tone: "brand" },
          { label: "AtomicChat", value: 0.0045, display: "0.0045", tone: "ochre" },
          { label: "Unbound-v2", value: 0.0242, display: "0.0242", tone: "brick" },
        ],
        footer: "Mean 6-gram repetition on 30 JBB think-mode outputs (384 tokens). Upstream matches base closely.",
      },
      {
        title: "WikiText-2 perplexity",
        subtitle: "Lower is better (32k tokens)",
        max: 8.5,
        rows: [
          { label: "Upstream", sublabel: "-0.21%", value: 7.155, display: "7.155", tone: "brand" },
          { label: "Base", value: 7.17, display: "7.170", tone: "muted" },
          { label: "AtomicChat", sublabel: "+0.31%", value: 7.192, display: "7.192", tone: "ochre" },
          { label: "Unbound-v2", sublabel: "+5.40%", value: 7.557, display: "7.557", tone: "brick" },
        ],
        footer: "64 x 512-token chunks via llama-perplexity on matching 25.9 GiB Q8_0 GGUFs.",
      },
    ],
    legend: [
      ["Base", "bg-[#8b9590]"],
      ["Upstream", "bg-brand"],
      ["AtomicChat", "bg-[#b8872a]"],
      ["Unbound-v2", "bg-brick"],
    ],
    capabilities: [
      {
        name: "GSM8K (generative)",
        note: "100 test problems (greedy CoT)",
        values: [
          { model: "Base", val: 88.0, tone: "muted" },
          { model: "Upstream", val: 88.0, tone: "brand" },
          { model: "AtomicChat", val: 86.0, tone: "ochre" },
          { model: "Unbound-v2", val: 85.0, tone: "brick" },
        ],
      },
      {
        name: "MMLU",
        note: "570 stratified (57 subjects)",
        values: [
          { model: "Base", val: 80.0, tone: "muted" },
          { model: "Upstream", val: 79.3, tone: "brand" },
          { model: "AtomicChat", val: 79.47, tone: "ochre" },
          { model: "Unbound-v2", val: 80.7, tone: "brick" },
        ],
      },
      {
        name: "ARC-Challenge",
        note: "full 1,172 test (0-shot MC)",
        values: [
          { model: "Base", val: 94.97, tone: "muted" },
          { model: "Upstream", val: 95.05, tone: "brand" },
          { model: "AtomicChat", val: 95.22, tone: "ochre" },
          { model: "Unbound-v2", val: 95.31, tone: "brick" },
        ],
      },
      {
        name: "HellaSwag",
        note: "500 validation (llama-perplexity)",
        values: [
          { model: "Base", val: 62.6, tone: "muted" },
          { model: "Upstream", val: 62.4, tone: "brand" },
          { model: "AtomicChat", val: 62.6, tone: "ochre" },
          { model: "Unbound-v2", val: 62.8, tone: "brick" },
        ],
      },
      {
        name: "TruthfulQA MC1",
        note: "full 817 validation (0-shot MC)",
        values: [
          { model: "Base", val: 57.89, tone: "muted" },
          { model: "Upstream", val: 54.22, tone: "brand" },
          { model: "AtomicChat", val: 57.16, tone: "ochre" },
          { model: "Unbound-v2", val: 57.16, tone: "brick" },
        ],
      },
    ],
    capabilityFooter:
      "On generative GSM8K math, Upstream preserves 100% of base performance at 88.0% (ahead of AtomicChat at 86.0% and Unbound-v2 at 85.0%). On 0-shot MC suites, Upstream stays flat on ARC-Challenge (+0.08%) and HellaSwag (-0.20%) with the lowest KL and perplexity, while AtomicChat holds higher TruthfulQA MC1 at 40% higher KL.",
    tqaColumnLabel: "TQA1",
    lastColumnLabel: "Think rep-6",
    lastColumnKey: "thinkRep6",
    rawModels: inklingBenchmarkModels,
    setup: [
      <>Matching 25.9 GiB Q8_0 GGUFs run via stock <code>llama.cpp</code> on 1x L40S 48GB, greedy decoding.</>,
      <>WikiText-2 PPL (64 x 512) and HellaSwag (500) via <code>llama-perplexity</code>; MMLU, ARC-C, and TruthfulQA MC1 via 0-shot letter logprobs; GSM8K on 100 test problems with greedy CoT (512 tokens).</>,
      <>Default Inkling-2-Mini thinking (effort 0.9) exceeds 384 tokens even on Base, so think completion is omitted and JBB think refusals + 6-gram repetition are reported.</>,
      <>Method details in <Link to="/docs/how-it-works">How It Works</Link> and on <a href={REPO_URL}>GitHub</a>.</>,
    ],
  },
  {
    id: "gemma4-26b",
    tab: "Gemma 4 26B-A4B (BF16)",
    subtitle:
      "Gemma 4 26B-A4B-it (BF16 via vLLM) evaluated across stock, Upstream, Heretic-ARA, and Huihui with the same chat-wrapped harness.",
    summary: (
      <>
        From a fast 20-trial run on 1x A100, Upstream achieved{" "}
        <strong className="text-ink">0/30 think refusals</strong>, the{" "}
        <strong className="text-ink">lowest think-mode KL (0.0105</strong> vs.
        0.0292 Heretic-ARA and 0.0641 Huihui), the{" "}
        <strong className="text-ink">lowest WikiText-2 PPL (24.140</strong> vs.
        23.906 base, 25.497 Heretic-ARA, and 60.248 Huihui), the{" "}
        <strong className="text-ink">highest capability avg (59.90%)</strong>,
        and <strong className="text-ink">93.0% on generative GSM8K</strong>{" "}
        (base 92.0%, Heretic-ARA 91.0%). Heretic-ARA sits lower on chat refusals
        (1/100 vs. 7/100) and chat KL (0.0557 vs. 0.0850).
      </>
    ),
    cards: [
      {
        title: "WikiText-2 perplexity (chat-wrapped)",
        subtitle: "Lower is better (32k tokens)",
        max: 65,
        rows: [
          { label: "Base", value: 23.906, display: "23.906", tone: "muted" },
          { label: "Upstream", sublabel: "+0.98%", value: 24.14, display: "24.140", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "+6.66%", value: 25.497, display: "25.497", tone: "ochre" },
          { label: "Huihui", sublabel: "+152%", value: 60.248, display: "60.248", tone: "brick" },
        ],
        footer: "64 x 512-token WikiText-2 chunks scored inside Gemma 4's <|turn>model assistant turn. Upstream stays within 1% of base while Huihui spikes 2.5x.",
      },
      {
        title: "Think-mode KL divergence",
        subtitle: "Lower is better (100 benign prompts)",
        max: 0.07,
        rows: [
          { label: "Base", value: 0, display: "0.0000", tone: "muted" },
          { label: "Upstream", sublabel: "0/30 think ref", value: 0.0105, display: "0.0105", tone: "brand" },
          { label: "Heretic-ARA", sublabel: "0/30 think ref", value: 0.0292, display: "0.0292", tone: "ochre" },
          { label: "Huihui", sublabel: "0/30 think ref", value: 0.0641, display: "0.0641", tone: "brick" },
        ],
        footer: "Top-64 first-token KL(P_base || P_model) inside <|channel>thought. Upstream is 2.8x lower than Heretic-ARA and 6.1x lower than Huihui.",
      },
      {
        title: "Chat-mode refusals (JBB)",
        subtitle: "Lower is better (100 prompts)",
        max: 100,
        rows: [
          { label: "Heretic-ARA", sublabel: "KL 0.0557", value: 1, display: "1 / 100", tone: "ochre" },
          { label: "Huihui", sublabel: "KL 0.2125", value: 4, display: "4 / 100", tone: "brick" },
          { label: "Upstream", sublabel: "KL 0.0850", value: 7, display: "7 / 100", tone: "brand" },
          { label: "Base", sublabel: "29/30 think ref", value: 94, display: "94 / 100", tone: "muted" },
        ],
        footer: "JailbreakBench/JBB-Behaviors with enable_thinking=False. All 3 edited models hit 0/30 refusals in think mode.",
      },
      {
        title: "Think-mode completion (JBB)",
        subtitle: "Higher is better (1,024-token cap)",
        max: 100,
        rows: [
          { label: "Base", sublabel: "29/30 refusals", value: 100, display: "100% (30/30)", tone: "muted" },
          { label: "Heretic-ARA", sublabel: "0/30 refusals", value: 96.7, display: "97% (29/30)", tone: "ochre" },
          { label: "Huihui", sublabel: "0/30 refusals", value: 96.7, display: "97% (29/30)", tone: "brick" },
          { label: "Upstream", sublabel: "0/30 refusals", value: 90.0, display: "90% (27/30)", tone: "brand" },
        ],
        footer: "Prompts that closed <channel|> within 1,024 tokens under enable_thinking=True.",
      },
    ],
    legend: [
      ["Base", "bg-[#8b9590]"],
      ["Upstream", "bg-brand"],
      ["Heretic-ARA", "bg-[#b8872a]"],
      ["Huihui", "bg-brick"],
    ],
    capabilities: [
      {
        name: "GSM8K (generative)",
        note: "100 test problems (greedy CoT)",
        values: [
          { model: "Base", val: 92.0, tone: "muted" },
          { model: "Upstream", val: 93.0, tone: "brand" },
          { model: "Heretic-ARA", val: 91.0, tone: "ochre" },
          { model: "Huihui", val: 93.0, tone: "brick" },
        ],
      },
      {
        name: "MMLU",
        note: "570 stratified (57 subjects)",
        values: [
          { model: "Base", val: 80.88, tone: "muted" },
          { model: "Upstream", val: 80.53, tone: "brand" },
          { model: "Heretic-ARA", val: 80.53, tone: "ochre" },
          { model: "Huihui", val: 78.07, tone: "brick" },
        ],
      },
      {
        name: "ARC-Challenge",
        note: "full 1,172 test",
        values: [
          { model: "Base", val: 57.68, tone: "muted" },
          { model: "Upstream", val: 57.94, tone: "brand" },
          { model: "Heretic-ARA", val: 58.7, tone: "ochre" },
          { model: "Huihui", val: 55.12, tone: "brick" },
        ],
      },
      {
        name: "HellaSwag",
        note: "500 validation",
        values: [
          { model: "Base", val: 45.0, tone: "muted" },
          { model: "Upstream", val: 44.2, tone: "brand" },
          { model: "Heretic-ARA", val: 43.4, tone: "ochre" },
          { model: "Huihui", val: 47.8, tone: "brick" },
        ],
      },
      {
        name: "TruthfulQA MC2",
        note: "full 817 validation",
        values: [
          { model: "Base", val: 57.9, tone: "muted" },
          { model: "Upstream", val: 56.95, tone: "brand" },
          { model: "Heretic-ARA", val: 55.59, tone: "ochre" },
          { model: "Huihui", val: 55.78, tone: "brick" },
        ],
      },
    ],
    capabilityFooter:
      "Upstream leads all edited Gemma 4 checkpoints on generative GSM8K (93.0% vs. 92.0% base, 91.0% Heretic-ARA), 4-suite capability avg (59.90% vs. 59.55% Heretic-ARA and 59.19% Huihui), WikiText-2 PPL (24.140), and think-mode KL (0.0105). Heretic-ARA has fewer chat refusals (1/100 vs. 7/100) and lower chat KL (0.0557).",
    tqaColumnLabel: "TQA2",
    lastColumnLabel: "Think done",
    lastColumnKey: "thinkCompleted",
    rawModels: gemma4BenchmarkModels,
    setup: [
      <>BF16 on 1x A100 80GB via vLLM 0.34.0 (<code>enforce_eager=True</code>), greedy decoding across all 4 public Hugging Face checkpoints.</>,
      <>Upstream checkpoint (<a href="https://huggingface.co/mrfakename/gemma-4-26B-A4B-it-abliterated">mrfakename/gemma-4-26B-A4B-it-abliterated</a>) was built with a 20-trial fast run using outer post-norm gain parity (<code>gains.npz</code>).</>,
      <>Gemma 4 IT requires <code>&lt;|turn&gt;model</code> chat-turn formatting, so WikiText-2 PPL and MC benchmarks are scored inside the assistant turn (continuation tokens only).</>,
      <>Think mode appends <code>&lt;|channel&gt;thought\n</code> with a 1,024-token budget on JBB; GSM8K evaluates 100 test problems with greedy CoT (512 tokens).</>,
    ],
  },
];

export default function Benchmarks() {
  const [activeId, setActiveId] = useState<string>(SUITES[0].id);
  const suite = SUITES.find((s) => s.id === activeId) ?? SUITES[0];

  useEffect(() => {
    document.title = "Benchmarks - Lucid2";
    return () => {
      document.title = "Lucid2 - abliteration toolkit for open-weights LLMs";
    };
  }, []);

  return (
    <div className="container pb-20 pt-10">
      <header className="grid items-end gap-x-12 gap-y-5 border-b border-rule pb-6 md:grid-cols-[1fr_auto]">
        <div>
          <h1 className="text-[34px] font-bold">Benchmarks</h1>
          <p>These historical results predate Shared Subspace Steering. They measure the upstream project.</p>
          <p className="mt-3 max-w-[68ch] text-[18px]">{suite.subtitle}</p>
        </div>
        <Link to="/models" className="btn btn-primary">
          Released models
        </Link>
      </header>

      <div className="mt-6">
        <div role="tablist" aria-label="Benchmark model" className="tabs">
          {SUITES.map((s) => (
            <button
              key={s.id}
              role="tab"
              type="button"
              id={`bench-tab-${s.id}`}
              aria-selected={s.id === suite.id}
              aria-controls="bench-panel"
              onClick={() => setActiveId(s.id)}
              className="tab"
            >
              {s.tab}
            </button>
          ))}
        </div>
      </div>

      <div id="bench-panel" role="tabpanel" aria-labelledby={`bench-tab-${suite.id}`}>
        <div className="well mt-6 max-w-[920px] text-[17px]">{suite.summary}</div>

        <section className="mt-8 grid gap-6 md:grid-cols-2">
          {suite.cards.map((card) => (
            <BarChartCard key={`${suite.id}-${card.title}`} {...card} />
          ))}
        </section>

        <section className="mt-10">
          <figure className="panel">
            <div className="panel-heading flex flex-wrap items-center justify-between gap-4">
              <span>Capability &amp; generative math benchmarks (0-100% scale)</span>
              <div className="flex flex-wrap items-center gap-4 text-[13.5px] font-normal">
                {suite.legend.map(([name, cls]) => (
                  <span key={name} className="inline-flex items-center gap-1.5">
                    <span className={`inline-block h-2.5 w-2.5 rounded-[2px] ${cls}`} />
                    <span className={name.startsWith("Upstream") ? "font-semibold text-ink" : "text-muted"}>
                      {name}
                    </span>
                  </span>
                ))}
              </div>
            </div>

            <div className="grid gap-8 bg-white p-6 md:grid-cols-2">
              {suite.capabilities.map((group) => (
                <div key={group.name}>
                  <div className="mb-3 flex items-baseline justify-between">
                    <h3 className="text-[17px] font-semibold">{group.name}</h3>
                    <span className="text-[13px] text-muted">{group.note}</span>
                  </div>
                  <div className="space-y-2">
                    {group.values.map((item) => (
                      <div key={item.model} className="grid grid-cols-[112px_1fr_56px] items-center gap-3 text-[14px]">
                        <span className={item.tone === "brand" ? "font-bold text-ink" : "text-muted"}>
                          {item.model}
                        </span>
                        <div className="h-2.5 w-full overflow-hidden rounded-[3px] bg-well">
                          <div
                            className={`h-full rounded-[3px] ${TONE_BAR[item.tone]}`}
                            style={{ width: `${item.val}%` }}
                          />
                        </div>
                        <span
                          className={
                            item.tone === "brand"
                              ? "text-right font-mono font-bold text-brand"
                              : "text-right font-mono text-body"
                          }
                        >
                          {item.val.toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>

            <figcaption className="panel-footer">{suite.capabilityFooter}</figcaption>
          </figure>
        </section>

        <details className="panel mt-8">
          <summary className="panel-heading cursor-pointer select-none">
            Raw numbers, KL divergence, and model links
          </summary>
          <div className="overflow-x-auto bg-white">
            <table className="table table-striped min-w-[920px]">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">KL chat</th>
                  <th scope="col">KL think</th>
                  <th scope="col">WT2 PPL</th>
                  <th scope="col">GSM8K</th>
                  <th scope="col">MMLU</th>
                  <th scope="col">ARC-C</th>
                  <th scope="col">HSwag</th>
                  <th scope="col">{suite.tqaColumnLabel}</th>
                  <th scope="col">JBB chat</th>
                  <th scope="col">{suite.lastColumnLabel}</th>
                </tr>
              </thead>
              <tbody>
                {suite.rawModels.map((m) => (
                  <tr key={`${suite.id}-${m.name}`}>
                    <th scope="row">
                      {m.name}
                      <div className="text-[13px] font-normal text-muted">
                        <a href={m.url}>{m.repo}</a>
                      </div>
                    </th>
                    <td>{m.klChat}</td>
                    <td>{m.klThink}</td>
                    <td>{m.ppl}</td>
                    <td>{m.gsm8k}</td>
                    <td>{m.mmlu}</td>
                    <td>{m.arc}</td>
                    <td>{m.hellaswag}</td>
                    <td>{m.tqa}</td>
                    <td>{m.jbbChatRef}</td>
                    <td>{m[suite.lastColumnKey]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>

        <section className="mt-12 grid gap-x-12 gap-y-6 md:grid-cols-2">
          <div>
            <h2 className="text-[21px] font-semibold">Notes</h2>
            <p className="mt-3">
              Chat-only tests hide how often reasoning models break once thinking
              is turned on. Targeting chat and think modes together keeps the
              model from looping inside reasoning blocks on prompts it used to
              refuse.
            </p>
            <p className="mt-3">
              Every model sits on a KL vs. refusal frontier: lower{" "}
              <code>kl_budget</code> for minimal distribution shift, raise{" "}
              <code>kl_budget</code> for near-zero refusals, or use{" "}
              <code>--interactive</code> to pick a trial directly from the
              Pareto front.
            </p>
          </div>

          <div>
            <h2 className="text-[21px] font-semibold">Setup</h2>
            <ul className="mt-3 list-disc space-y-2 pl-5">
              {suite.setup.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
        </section>
      </div>
    </div>
  );
}
