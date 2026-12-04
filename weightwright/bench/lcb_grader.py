# Weightwright: LiveCodeBench test runner, run inside the grading container (stdlib only).
#
# Port of lcb_runner/evaluation/testing_util.py and the check_correctness logic of
# lcb_runner/evaluation/compute_code_generation_metrics.py from LiveCodeBench at commit
# 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 (https://github.com/LiveCodeBench/LiveCodeBench).
#
#   MIT License. Copyright (c) 2024 LiveCodeBench.
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
#   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
#   to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above
#   copyright notice and this permission notice shall be included in all copies or substantial portions of the
#   Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
#   LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
#   SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
#   OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
#   DEALINGS IN THE SOFTWARE.
#
# Kept identical to upstream: the import prelude, the per-test SIGALRM timeout (default 6 s), stop at the first
# failing test, the error codes (-1 global timeout, -2 wrong answer, -3 time limit, -4 runtime error), the
# "class Solution" rule for call-based tests, the stdin mocks, the __main__ unwrapping, the line/Decimal comparison
# of stdout, reliability_guard, and the global timeout (timeout + 1) * n_tests + 5 s.
# Changed (documented in docs/RESEARCH.md §17):
# - each (problem, sample) runs in a fresh `python` process started by a thread pool, instead of a
#   multiprocessing.Process inside a ProcessPoolExecutor; the result comes back over a pipe (fd 3), so prints from
#   the solution cannot corrupt it;
# - an optional address-space limit per process (upstream passes none; the container has its own memory limit);
# - results are appended as they finish, and a restarted run skips finished (id, sample) pairs;
# - code that cannot be run (empty code, missing method): upstream unpacks the grader's None inside its try block
#   and returns [-4] "Error during testing: ..."; the port returns the same.
#
# Usage (main):  python lcb_grader.py --jobs JOBS.jsonl --tests DIR --out RESULTS.jsonl [--workers 12] [--timeout 6]
#   JOBS rows: {"id", "sample", "tests": "<file name in DIR>", "code"}; DIR files: {"inputs","outputs","fn_name"}
#   (optionally gzip-compressed, name ending in .gz).
# Usage (child, internal): python lcb_grader.py --child TESTS_FILE TIMEOUT MEM_BYTES RESULT_FD  (code on stdin)

import argparse
import ast
import faulthandler
import gzip
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from io import StringIO
from types import ModuleType
from unittest.mock import mock_open, patch

import_string = "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\nfrom heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\nfrom statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\nfrom io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\nimport string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\nimport math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\nimport io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"

GRADER_VERSION = "lcb-port-1"


def truncatefn(s, length=300):
    if not isinstance(s, str):
        s = str(s)
    if len(s) <= length:
        return s
    return s[: length // 2] + "...(truncated) ..." + s[-length // 2 :]


class TimeoutException(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutException


class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = StringIO()
        self._stringio.close = lambda x=None: 1
        return self

    def __exit__(self, *args):
        self.append(self._stringio.getvalue())
        del self._stringio
        sys.stdout = self._stdout


class MockBuffer:
    def __init__(self, inputs):
        self.inputs = inputs.encode("utf-8")

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self.inputs.split(b"\n")[0] + b"\n"


class MockStdinWithBuffer:
    def __init__(self, inputs):
        self.inputs = inputs
        self._stringio = StringIO(inputs)
        self.buffer = MockBuffer(inputs)

    def read(self, *args):
        return self.inputs

    def readline(self, *args):
        return self._stringio.readline(*args)

    def readlines(self, *args):
        return self.inputs.split("\n")

    def __getattr__(self, name):
        return getattr(self._stringio, name)


def clean_if_name(code):
    try:
        astree = ast.parse(code)
        last_block = astree.body[-1]
        if isinstance(last_block, ast.If):
            condition = last_block.test
            if ast.unparse(condition).strip() == "__name__ == '__main__'":
                code = ast.unparse(astree.body[:-1]) + "\n" + ast.unparse(last_block.body)
    except Exception:
        pass
    return code


def make_function(code):
    try:
        import_stmts = []
        all_other_stmts = []
        astree = ast.parse(code)
        for stmt in astree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                import_stmts.append(stmt)
            else:
                all_other_stmts.append(stmt)
        function_ast = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=all_other_stmts,
            decorator_list=[],
            lineno=-1,
        )
        return import_string + "\n" + ast.unparse(import_stmts) + "\n" + ast.unparse(function_ast)
    except Exception:
        return code


def call_method(method, inputs):
    if isinstance(inputs, list):
        inputs = "\n".join(inputs)
    inputs_line_iterator = iter(inputs.split("\n"))
    mock_stdin = MockStdinWithBuffer(inputs)

    @patch("builtins.open", mock_open(read_data=inputs))
    @patch("sys.stdin", mock_stdin)
    @patch("sys.stdin.readline", lambda *args: next(inputs_line_iterator))
    @patch("sys.stdin.readlines", lambda *args: inputs.split("\n"))
    @patch("sys.stdin.read", lambda *args: inputs)
    def _inner_call_method(_method):
        try:
            return _method()
        except SystemExit:
            pass

    return _inner_call_method(method)


def get_function(compiled_sol, fn_name):
    try:
        assert hasattr(compiled_sol, fn_name)
        return getattr(compiled_sol, fn_name)
    except Exception:
        return None


def compile_code(code, timeout):
    signal.alarm(timeout)
    try:
        tmp_sol = ModuleType("tmp_sol", "")
        exec(code, tmp_sol.__dict__)
        compiled_sol = tmp_sol.Solution() if "class Solution" in code else tmp_sol
        assert compiled_sol is not None
    finally:
        signal.alarm(0)
    return compiled_sol


def convert_line_to_decimals(line):
    try:
        return True, [Decimal(elem) for elem in line.split()]
    except Exception:
        return False, []


def get_stripped_lines(val):
    val = val.strip()
    return [val_line.strip() for val_line in val.split("\n")]


def grade_call_based(code, all_inputs, all_outputs, fn_name, timeout):
    code = import_string + "\n\n" + code
    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return None
    method = get_function(compiled_sol, fn_name)
    if method is None:
        return None
    all_inputs = [[json.loads(line) for line in inputs.split("\n")] for inputs in all_inputs]
    all_outputs = [json.loads(output) for output in all_outputs]
    total_execution = 0
    all_results = []
    for gt_inp, gt_out in zip(all_inputs, all_outputs):
        signal.alarm(timeout)
        faulthandler.enable()
        try:
            start = time.time()
            prediction = method(*gt_inp)
            total_execution += time.time() - start
            signal.alarm(0)
            if isinstance(prediction, tuple):
                prediction = list(prediction)
            tmp_result = prediction == gt_out
            all_results.append(tmp_result)
            if not tmp_result:
                return all_results, {
                    "output": truncatefn(prediction),
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                    "error_code": -2,
                    "error_message": "Wrong Answer",
                }
        except Exception as e:
            signal.alarm(0)
            if "timeoutexception" in repr(e).lower():
                all_results.append(-3)
                return all_results, {
                    "error": repr(e),
                    "error_code": -3,
                    "error_message": "Time Limit Exceeded",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }
            all_results.append(-4)
            return all_results, {
                "error": repr(e),
                "error_code": -4,
                "error_message": "Runtime Error",
                "inputs": truncatefn(gt_inp),
                "expected": truncatefn(gt_out),
            }
        finally:
            signal.alarm(0)
            faulthandler.disable()
    return all_results, {"execution time": total_execution}


def grade_stdio(code, all_inputs, all_outputs, timeout):
    code = clean_if_name(code)
    code = make_function(code)
    compiled_sol = compile_code(code, timeout)
    if compiled_sol is None:
        return None
    method = get_function(compiled_sol, "wrapped_function")
    if method is None:
        return None
    all_results = []
    total_execution_time = 0
    for gt_inp, gt_out in zip(all_inputs, all_outputs):
        signal.alarm(timeout)
        faulthandler.enable()
        signal.alarm(timeout)
        with Capturing() as captured_output:
            try:
                start = time.time()
                call_method(method, gt_inp)
                total_execution_time += time.time() - start
                signal.alarm(0)
            except Exception as e:
                signal.alarm(0)
                if "timeoutexception" in repr(e).lower():
                    all_results.append(-3)
                    return all_results, {
                        "error": repr(e),
                        "error_code": -3,
                        "error_message": "Time Limit Exceeded",
                        "inputs": truncatefn(gt_inp),
                        "expected": truncatefn(gt_out),
                    }
                all_results.append(-4)
                return all_results, {
                    "error": repr(e),
                    "error_code": -4,
                    "error_message": "Runtime Error",
                    "inputs": truncatefn(gt_inp),
                    "expected": truncatefn(gt_out),
                }
            finally:
                signal.alarm(0)
                faulthandler.disable()
        prediction = captured_output[0]
        stripped_prediction_lines = get_stripped_lines(prediction)
        stripped_gt_out_lines = get_stripped_lines(gt_out)
        wa = {
            "output": truncatefn(prediction),
            "inputs": truncatefn(gt_inp),
            "expected": truncatefn(gt_out),
            "error_code": -2,
        }
        if len(stripped_prediction_lines) != len(stripped_gt_out_lines):
            all_results.append(-2)
            wa["error_message"] = "Wrong answer: mismatched output length"
            return all_results, wa
        for idx, (pred_line, gt_line) in enumerate(zip(stripped_prediction_lines, stripped_gt_out_lines)):
            wa["error_message"] = (
                f"Wrong answer at output_line_idx={idx}: {truncatefn(pred_line)} != {truncatefn(gt_line)}"
            )
            if pred_line == gt_line:
                continue
            ok, dec_pred = convert_line_to_decimals(pred_line)
            if not ok:
                all_results.append(-2)
                return all_results, wa
            ok, dec_gt = convert_line_to_decimals(gt_line)
            if not ok:
                all_results.append(-2)
                return all_results, wa
            if dec_pred == dec_gt:
                continue
            all_results.append(-2)
            return all_results, wa
        all_results.append(True)
    return all_results, {"execution time": total_execution_time}


def reliability_guard(maximum_memory_bytes=None):
    """Upstream's guard (NOT a security sandbox; the container is). Same calls, same order."""
    if maximum_memory_bytes:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
        resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
    faulthandler.disable()
    import builtins

    builtins.quit = None
    os.environ["OMP_NUM_THREADS"] = "1"
    for name in (
        "kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork", "forkpty",
        "killpg", "rename", "renames", "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown",
        "chroot", "lchflags", "lchmod", "lchown", "getcwd", "chdir",
    ):  # fmt: skip
        setattr(os, name, None)
    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    subprocess.Popen = None
    builtins.help = None
    for mod in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[mod] = None


def run_test(in_outs, code, timeout, mem_bytes):
    signal.signal(signal.SIGALRM, timeout_handler)
    reliability_guard(mem_bytes)
    fn_name = in_outs.get("fn_name")
    signal.alarm(timeout)
    try:
        if fn_name is not None:
            results, metadata = grade_call_based(
                code, in_outs["inputs"], in_outs["outputs"], fn_name, timeout
            )
        else:
            results, metadata = grade_stdio(code, in_outs["inputs"], in_outs["outputs"], timeout)
        return results, metadata
    except Exception as e:  # includes unpacking a None result, as upstream
        return [-4], {"error_code": -4, "error_message": f"Error during testing: {e}"}
    finally:
        signal.alarm(0)


def read_tests(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def child_main(tests_path, timeout, mem_bytes, fd):
    sys.set_int_max_str_digits(50000)
    result_fd = os.fdopen(fd, "w", encoding="utf-8")
    code = sys.stdin.read()
    in_outs = read_tests(tests_path)
    results, metadata = run_test(in_outs, code, timeout, mem_bytes)
    result_fd.write(json.dumps({"results": results, "metadata": metadata}, default=str))
    result_fd.flush()
    os._exit(0)  # skip interpreter teardown (the guard has disabled parts of os)


def grade_one(job, tests_dir, timeout, mem_bytes):
    tests_path = os.path.join(tests_dir, job["tests"])
    in_outs = read_tests(tests_path)
    n_tests = len(in_outs["inputs"])
    global_timeout = (timeout + 1) * n_tests + 5
    r_fd, w_fd = os.pipe()
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [
            sys.executable,
            os.path.abspath(__file__),
            "--child",
            tests_path,
            str(timeout),
            str(mem_bytes),
            str(w_fd),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        pass_fds=(w_fd,),
        start_new_session=True,
    )
    os.close(w_fd)
    chunks = []

    def reader():
        with os.fdopen(r_fd, "r", encoding="utf-8") as f:
            chunks.append(f.read())

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    try:
        proc.stdin.write(job["code"].encode("utf-8"))
        proc.stdin.close()
    except BrokenPipeError:
        pass
    timed_out = False
    try:
        proc.wait(timeout=global_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    th.join(timeout=10)
    raw = "".join(chunks)
    results, metadata = None, {}
    if raw and not timed_out:
        try:
            parsed = json.loads(raw)
            results, metadata = parsed["results"], parsed["metadata"]
        except (ValueError, KeyError):
            results = None
    if results is None:
        results = [-1] * n_tests
        if not metadata:
            metadata = {"error_code": -1, "error_message": "global timeout" if timed_out else "child died"}
    passed = len(results) > 0 and all(r is True for r in results)
    return {
        "id": job["id"],
        "sample": job["sample"],
        "passed": passed,
        "results": results,
        "n_tests": n_tests,
        "metadata": metadata,
        "returncode": proc.returncode,
        "global_timeout": timed_out,
        "seconds": round(time.monotonic() - t0, 3),
    }


def main(argv):
    if len(argv) >= 2 and argv[1] == "--child":
        child_main(argv[2], int(argv[3]), int(argv[4]), int(argv[5]))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=6)
    ap.add_argument("--mem-bytes", type=int, default=0)
    args = ap.parse_args(argv[1:])
    sys.set_int_max_str_digits(50000)
    with open(args.jobs, encoding="utf-8") as f:
        jobs = [json.loads(line) for line in f if line.strip()]
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["id"], r["sample"]))
    todo = [j for j in jobs if (j["id"], j["sample"]) not in done]
    lock = threading.Lock()
    t0 = time.monotonic()
    with open(args.out, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.workers) as ex:

        def work(job):
            res = grade_one(job, args.tests, args.timeout, args.mem_bytes)
            with lock:
                out.write(json.dumps(res, default=str) + "\n")
                out.flush()

        list(ex.map(work, todo))
    summary = {
        "grader": GRADER_VERSION,
        "python": sys.version,
        "jobs": len(jobs),
        "skipped_already_done": len(jobs) - len(todo),
        "workers": args.workers,
        "timeout": args.timeout,
        "mem_bytes": args.mem_bytes,
        "seconds": round(time.monotonic() - t0, 2),
        "cpu_count": os.cpu_count(),
    }
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("WW_GRADER_SUMMARY " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
