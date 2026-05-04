"""AetherMind-Sovereign :: Benchmark Suite v2"""
import sys, os, time, json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.telemetry import setup_logging
from agents.controller import RecursiveLAM
from core.inference import LlamaInference
from core.models import VerificationStatus

setup_logging()

BENCHMARK_QUERIES = [
    "Analyse the trade-offs between 1-bit and 4-bit LLM quantisation.",
    "Summarise recent advances in autonomous multi-agent reasoning.",
    "What are the key challenges in low-resource NLP for clinical text?",
    "Compare transformer self-attention complexity to linear attention variants.",
    "Evaluate the reproducibility crisis in deep learning research.",
]

def run_benchmark(max_steps: int = 6) -> list[dict]:
    print(f"\n{'='*60}")
    print("  AetherMind-Sovereign :: Benchmark Suite v2")
    print(f"{'='*60}\n")

    llm = LlamaInference()
    mode = "MockLLM" if llm.using_mock else "GGUF Model"
    print(f"Inference backend : {mode}")
    print(f"Max steps/query   : {max_steps}\n")

    results = []
    for i, query in enumerate(BENCHMARK_QUERIES, 1):
        print(f"[{i}/{len(BENCHMARK_QUERIES)}] {query[:60]}...")
        t0 = time.time()
        agent = RecursiveLAM(llm, max_steps=max_steps)
        state = agent.run(query)
        latency = (time.time() - t0) * 1000

        n_verified = sum(1 for c in state.claims if c.status == VerificationStatus.VERIFIED)
        confidence = state.synthesis_report.confidence_score if state.synthesis_report else 0.0

        result = {
            "query": query,
            "steps": state.current_step,
            "latency_ms": round(latency, 1),
            "resolved": state.is_resolved,
            "claims": len(state.claims),
            "verified": n_verified,
            "confidence": round(confidence, 3),
            "hypotheses": len(state.hypotheses),
            "errors": len(state.error_log),
        }
        results.append(result)
        print(f"   ✅ {state.current_step} steps | {latency:.0f}ms | conf={confidence:.0%} | verified={n_verified}/{len(state.claims)}\n")

    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    avg_lat = sum(r["latency_ms"] for r in results) / len(results)
    avg_conf = sum(r["confidence"] for r in results) / len(results)
    resolved_pct = sum(1 for r in results if r["resolved"]) / len(results) * 100
    print(f"Avg Latency   : {avg_lat:.0f} ms")
    print(f"Avg Confidence: {avg_conf:.0%}")
    print(f"Resolved      : {resolved_pct:.0f}%")
    print(f"{'='*60}\n")

    # Save JSON report
    report_dir = os.path.join(os.path.dirname(__file__), "..", "run_logs")
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, f"benchmark_{int(time.time())}.json")
    with open(report_path, "w") as f:
        json.dump({"results": results, "summary": {
            "avg_latency_ms": round(avg_lat, 1),
            "avg_confidence": round(avg_conf, 3),
            "resolved_pct": round(resolved_pct, 1),
        }}, f, indent=2)
    print(f"Report saved → {report_path}")
    return results

if __name__ == "__main__":
    run_benchmark()
