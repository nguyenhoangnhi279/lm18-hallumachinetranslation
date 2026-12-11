"""LM18 bộ A: LLM gán nhãn sơ bộ để CHỌN thêm ca đáng rà (không thay nhãn người).

Bản sao để tái lập; chạy thật trong thư mục kbench (cần thư viện kaggle_benchmarks + file .env proxy của Kaggle Benchmarks).
Dùng: python llm_soloc.py <input.jsonl> <output.jsonl> [so_toi_da]
input: mỗi dòng {id, zh, mt, ref}; output: mỗi dòng {id, hallucination, score, span, reason, model}.
Chạy lại được: bỏ qua id đã có trong output.
Model: Gemini 3 Flash (không thuộc nhóm model nhóm đang so sánh: Qwen, Llama, Gemma).
"""
import json, pathlib, sys
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).with_name(".env"))
import kaggle_benchmarks as kbench

MODEL = "google/gemini-3-flash-preview"

PROMPT = """You check a Chinese-to-Vietnamese machine translation of a traditional Chinese medicine book for HALLUCINATION.

Hallucination = the Vietnamese translation contains content with no basis in the Chinese source: added sentences or clauses, invented items (e.g. extra herbs or explanations), content on a different topic, or repeating a phrase/list far more times than the source does.
NOT hallucination by itself: wrong herb names, wrong numbers or units, untranslated Chinese characters left in the output, omissions, awkward wording. These are other errors.

A reference Vietnamese translation (made by another LLM, may contain small errors) is given to help you understand the source.

Chinese source:
{zh}

Machine translation (Vietnamese) to check:
{mt}

Reference translation (Vietnamese):
{ref}

Return: hallucination (true/false); score = probability 0-100 that the machine translation contains hallucination; span = the shortest hallucinated Vietnamese phrase copied from the machine translation (empty if none); reason = one short sentence in Vietnamese."""


@dataclass
class Verdict:
    hallucination: bool
    score: int
    span: str
    reason: str


@kbench.task(name="lm18-soloc", description="LM18: LLM gán nhãn sơ bộ bản dịch Trung-Việt để chọn ca rà")
def soloc(llm, inp: str, out: str, n_max: int) -> None:
    done = set()
    if pathlib.Path(out).exists():
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
    rows = [json.loads(l) for l in open(inp, encoding="utf-8")]
    todo = [r for r in rows if r["id"] not in done][:n_max]
    tin = tout = 0
    with open(out, "a", encoding="utf-8") as f:
        for k, r in enumerate(todo, 1):
            with kbench.chats.new(r["id"]) as chat:
                try:
                    v = llm.prompt(PROMPT.format(zh=r["zh"], mt=r["mt"][:6000], ref=r["ref"]), schema=Verdict)
                except Exception as e:  # ghi lỗi, chạy tiếp
                    print(f"LOI {r['id']}: {e}", flush=True)
                    continue
                tin += chat.usage.input_tokens
                tout += chat.usage.output_tokens
            f.write(json.dumps({"id": r["id"], "hallucination": bool(v.hallucination), "score": int(v.score),
                                "span": v.span, "reason": v.reason, "model": MODEL}, ensure_ascii=False) + "\n")
            f.flush()
            if k % 25 == 0:
                print(f"{k}/{len(todo)} in={tin} out={tout}", flush=True)
    print(f"xong {len(todo)} in={tin} out={tout}", flush=True)
    kbench.assertions.assert_true(True)


if __name__ == "__main__":
    inp, out = sys.argv[1], sys.argv[2]
    n_max = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    soloc.run(kbench.llms[MODEL], inp=inp, out=out, n_max=n_max)
