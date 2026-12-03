#!/usr/bin/env python3
"""
BabyVision MLLM Evaluation Script (vLLM version)

Evaluates multimodal large language models locally on the BabyVision benchmark
using vLLM, and an LLM judge API to assess answer correctness.

Usage:
    python evaluate_vllm_model.py --model-path /path/to/Qwen3-VL-8B-Instruct ...
"""

import os
import json
import regex
import argparse
import uuid
import time
import tempfile
from tqdm import tqdm
from vllm import LLM, SamplingParams

from utils import LLM_JUDGE_PROMPT, format_choices, image_to_base64, extract_boxed_answer

# Global clients for Judge (initialized in main)
client_judge = None
JUDGE_MODEL_NAME = None


def result_key(item):
    """Normalize task IDs so numeric and string JSON representations match."""
    return str(item["Id"])


def load_result_file(path):
    """Load and validate an existing result array."""
    if not os.path.exists(path):
        return []

    with open(path, "r") as f:
        results = json.load(f)

    if not isinstance(results, list):
        raise ValueError(f"Resume result must be a JSON array: {path}")
    return results


def load_partial_results(path):
    """Load durable JSONL checkpoints, tolerating a truncated final line."""
    if not os.path.exists(path):
        return []

    results = []
    with open(path, "r") as f:
        lines = f.readlines()

    for line_num, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            if line_num == len(lines):
                print(f"Warning: Ignoring truncated checkpoint line in {path}")
                with open(path, "w") as checkpoint:
                    for result in results:
                        checkpoint.write(
                            json.dumps(result, ensure_ascii=False) + "\n"
                        )
                    checkpoint.flush()
                    os.fsync(checkpoint.fileno())
                break
            raise ValueError(f"Invalid checkpoint JSON at {path}:{line_num}")
    return results


def collect_resume_results(output_path, partial_path, valid_ids):
    """Collect successful results without allowing stale or foreign task IDs."""
    completed = {}
    final_results = load_result_file(output_path)
    seen = set()
    for result in final_results:
        if not isinstance(result, dict) or "Id" not in result:
            raise ValueError(f"Invalid resume record in {output_path}: missing Id")
        key = result_key(result)
        if key in seen:
            raise ValueError(f"Duplicate task Id {result['Id']} in {output_path}")
        if key not in valid_ids:
            raise ValueError(
                f"Task Id {result['Id']} from {output_path} is not in the test data"
            )
        seen.add(key)
        if "Error" not in result:
            completed[key] = result

    # The partial file is an append-only retry log, so repeated IDs are valid.
    for result in load_partial_results(partial_path):
        if not isinstance(result, dict) or "Id" not in result:
            raise ValueError(f"Invalid resume record in {partial_path}: missing Id")
        key = result_key(result)
        if key not in valid_ids:
            raise ValueError(
                f"Task Id {result['Id']} from {partial_path} is not in the test data"
            )
        if "Error" not in result:
            completed[key] = result
    return completed


def append_result_checkpoint(path, result):
    """Durably append one completed result for interruption-safe resume."""
    with open(path, "a") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json_atomic(path, results):
    """Write a complete result array without exposing a partial JSON file."""
    output_dir = os.path.dirname(path) or "."
    with tempfile.NamedTemporaryFile(
        mode="w",
        dir=output_dir,
        prefix=f".{os.path.basename(path)}.",
        suffix=".tmp",
        delete=False,
    ) as f:
        temp_path = f.name
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, path)


def process_judge(data):
    """Process only the judge evaluation task using an API."""
    NUM_RETRIES = 3
    
    question = data['question']
    answer = data['answer']
    extracted_answer = data['extracted_answer']
    model_output_result = data['model_output_result']
    
    for _ in range(NUM_RETRIES):
        try:
            # Call the judge model
            judge_model_completion = client_judge.chat.completions.create(
                model=JUDGE_MODEL_NAME,
                messages=[{
                    "role": "user",
                    "content": LLM_JUDGE_PROMPT.format(
                        question=question,
                        groundtruth=answer,
                        modeloutput=extracted_answer
                    )
                }],
                max_tokens=500,
                stream=False
            )

            judge_response_clean = str(judge_model_completion.choices[0].message.content).strip().lower()

            if 'true' in judge_response_clean:
                llm_judge_result = True
            elif 'false' in judge_response_clean:
                llm_judge_result = False
            else:
                llm_judge_result = False
                print(f"Warning: Unable to parse judge response: {judge_response_clean}")

            return {
                "Id": data['Id'],
                "Question": question,
                "ModelReasoning": "",  # vLLM standard text output doesn't natively split reasoning unless explicitly parsed
                "ModelResult": model_output_result,
                "GroundTruth": answer,
                "ExtractedAnswer": extracted_answer,
                "LLMJudgeResult": llm_judge_result,
                "Type": data['Type'],
                "Subtype": data['Subtype'],
            }
        except Exception as e:
            print(f"Error during judging ID {data['Id']}: {e}. Retrying...")
            time.sleep(10) # Give it a small breath before retry

    # Return error result after all retries failed
    return {
        "Id": data['Id'],
        "Question": question,
        "ModelReasoning": "",
        "ModelResult": model_output_result,
        "GroundTruth": answer,
        "ExtractedAnswer": extracted_answer,
        "LLMJudgeResult": False,
        "Error": "Judge API Error",
        "Type": data['Type'],
        "Subtype": data['Subtype'],
    }


def main():
    global client_judge, JUDGE_MODEL_NAME

    parser = argparse.ArgumentParser(
        description="Evaluate local MLLM via vLLM on BabyVision benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--model-path", type=str, required=True, help="Path to local model (e.g. Qwen3-VL-8B-Instruct)")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Tensor parallel size for vLLM")
    parser.add_argument("--judge-api-key", type=str, default="SOQMfqF8PzLpukRPOEBN4MIber15KdN1", help="Judge API key")
    parser.add_argument("--judge-endpoint", type=str, default="https://aidp.bytedance.net/api/modelhub/online/v2/crawl", help="Judge Azure endpoint")
    parser.add_argument("--judge-api-version", type=str, default="2024-02-01", help="Judge API version")
    parser.add_argument("--judge-model-name", type=str, default="gpt-5.2-2025-12-11", help="Judge model name")
    parser.add_argument("--test-json-path", type=str, required=True, help="Path to test JSONL file")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--num-passes", type=int, default=3, help="Number of evaluation passes (default: 3)")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed task IDs and continue from incremental checkpoints",
    )

    args = parser.parse_args()

    JUDGE_MODEL_NAME = args.judge_model_name

    # Generate a random logid for this session
    session_logid = uuid.uuid4().hex

    # The issue is that httpx (used internally by openai) is automatically picking up
    # the environment variables (http_proxy, https_proxy) and failing to parse them.
    # To fix this, we can temporarily remove the proxy environment variables just
    # for this Python process before initializing the client.
    original_http_proxy = os.environ.pop("http_proxy", None)
    original_https_proxy = os.environ.pop("https_proxy", None)
    original_HTTP_PROXY = os.environ.pop("HTTP_PROXY", None)
    original_HTTPS_PROXY = os.environ.pop("HTTPS_PROXY", None)
    original_all_proxy = os.environ.pop("all_proxy", None)
    original_ALL_PROXY = os.environ.pop("ALL_PROXY", None)
    original_no_proxy = os.environ.pop("no_proxy", None)
    original_NO_PROXY = os.environ.pop("NO_PROXY", None)

    from openai import AzureOpenAI
    
    # Force standard http client without proxy explicitly
    import httpx
    http_client = httpx.Client(proxy=None)
    
    client_judge = AzureOpenAI(
        api_key=args.judge_api_key,
        api_version=args.judge_api_version,
        azure_endpoint=args.judge_endpoint,
        default_headers={"X-TT-LOGID": session_logid},
        http_client=http_client,
        timeout=1800,
    )

    # Initialize vLLM Engine locally
    print(f"Initializing vLLM Engine from {args.model_path}...")
    llm = LLM(
        model=args.model_path,
        max_model_len=32768,               # 👈 从 16384 提升至 32768
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 1}, 
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_chunked_prefill=True
    )
    
    # original sampling params
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        max_tokens=32768,
    )

    # Load test data
    meta_data = []
    with open(args.test_json_path, "r") as f:
        for line in f:
            if line.strip():
                meta_data.append(json.loads(line.strip()))

    print(f"Loaded {len(meta_data)} tasks from {args.test_json_path}")

    # Prepare data for processing
    data = []
    test_json_dir = os.path.dirname(args.test_json_path)

    for item in meta_data:
        image_path = os.path.join(test_json_dir, item['image'])
        image_base64 = image_to_base64(image_path)

        if item['ansType'] == "blank":
            question = item['question']
            answer = item['blankAns']
        else:
            question = item['question'] + "\nChoices:\n" + format_choices(item['options'])
            answer = chr(65 + int(item['choiceAns']))

        question += "\nThink about the question and give your final answer in \\boxed{Answer} format." # BabyVision format
        # question += "\nPlease reason step by step, and put your final answer within \\boxed{}." # Qwen35 format

        data.append({
            "Id": item['taskId'],
            "question": question,
            "image": image_base64, # this includes data:image/... base64 prefix
            "answer": answer,
            "Type": item['type'],
            "Subtype": item['subtype'],
        })

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nConfiguration:")
    print(f"  Model Path: {args.model_path}")
    print(f"  Tensor Parallel Size: {args.tensor_parallel_size}")
    print(f"  Judge: {JUDGE_MODEL_NAME} (Azure API)")
    print(f"  Tasks: {len(data)}")
    print(f"  Mode: Single-process sequential with API Rate Limit (10 req/min)")
    print(f"  Passes: {args.num_passes}")
    print(f"  Resume: {args.resume}")
    print()

    for pass_num in range(args.num_passes):
        print(f"Starting pass {pass_num + 1}/{args.num_passes}...")

        output_path = os.path.join(args.output_dir, f"vllm_model_results_run_{pass_num + 1}.json")
        partial_path = output_path + ".partial.jsonl"
        completed = {}
        if args.resume:
            valid_ids = {result_key(d) for d in data}
            if len(valid_ids) != len(data):
                raise ValueError("Test data contains duplicate task IDs; resume is unsafe")
            completed = collect_resume_results(output_path, partial_path, valid_ids)
            print(
                f"Resume status: {len(completed)}/{len(data)} tasks already complete"
            )

        pending_data = [d for d in data if result_key(d) not in completed]
        if not pending_data:
            ordered_results = [completed[result_key(d)] for d in data]
            write_json_atomic(output_path, ordered_results)
            if os.path.exists(partial_path):
                os.remove(partial_path)
            print(f"Pass {pass_num + 1} already complete; skipping inference and judging.")
            continue

        # Stage 1: Batch Inference with vLLM
        print(
            f"Stage 1: Running vLLM local batch inference for "
            f"{len(pending_data)} pending tasks..."
        )
        messages_list = []
        for d in pending_data:
            messages_list.append([
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": d['image']}},
                        {"type": "text", "text": d['question']},
                    ]
                }
            ])
            
        # vLLM batch generation
        outputs = llm.chat(messages_list, sampling_params=sampling_params)
        
        # Merge generation results into data
        judge_input_data = []
        for d, out in zip(pending_data, outputs):
            model_output_result = out.outputs[0].text
            extracted_answer = extract_boxed_answer(model_output_result)
            
            judge_item = d.copy()
            judge_item['model_output_result'] = model_output_result
            judge_item['extracted_answer'] = extracted_answer
            judge_input_data.append(judge_item)

        # Stage 2: Single Process Judging via API
        print("Stage 2: Evaluating answers with Judge API (Rate limited: ~10 req/min)...")
        for judge_item in tqdm(judge_input_data, desc=f"Judging Pass {pass_num + 1}"):
            res = process_judge(judge_item)
            completed[result_key(res)] = res
            if args.resume:
                append_result_checkpoint(partial_path, res)
            # Rate Limit Enforcement: 60 requests per minute means 1 request every 1 seconds.
            # We sleep for 1 seconds to be safely under the limit.
            time.sleep(1)

        results = [completed[result_key(d)] for d in data]
        write_json_atomic(output_path, results)
        if args.resume and os.path.exists(partial_path):
            os.remove(partial_path)

        correct_count = sum(1 for r in results if r['LLMJudgeResult'])
        print(f"\n{'=' * 50}")
        print(f"Pass {pass_num + 1} Complete")
        print(f"{'=' * 50}")
        print(f"Total: {len(results)}")
        print(f"Correct: {correct_count}")
        print(f"Accuracy: {correct_count / len(results) * 100:.2f}%")
        print(f"Results saved to: {output_path}")
        print(f"{'=' * 50}\n")


if __name__ == "__main__":
    main()
