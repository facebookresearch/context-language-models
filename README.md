# Context Language Models (CLMs)

<p align="center">
  <a href="https://rulinshao.github.io/">Rulin Shao</a><sup>1,2</sup>,
  <a href="https://www.szj.io/">Shannon Zejiang Shen</a><sup>3</sup>,
  <a href="https://oseyincs.io/">Junjie Oscar Yin</a><sup>1,2</sup>,
  <a href="https://yuetl9.github.io/">Yuetai Li</a><sup>1</sup>,
  <a href="https://minhengwang.github.io/">Minheng Wang</a><sup>1</sup>,
  <a href="https://ivison.id.au">Hamish Ivison</a><sup>1</sup>,
  <a href="https://people.ece.uw.edu/radha/">Radha Poovendran</a><sup>1</sup>,
  <a href="https://natolambert.com/">Nathan Lambert</a><sup>4</sup>,
  <a href="https://tengxiao1.github.io/">Teng Xiao</a><sup>1</sup>,
  <a href="https://ai.meta.com/people/209431298931133/mike-lewis/">Mike Lewis</a><sup>2</sup>,
  <a href="https://scottyih.org/">Wen-tau Yih</a><sup>2</sup>,
  <a href="https://homes.cs.washington.edu/~lsz/">Luke Zettlemoyer</a><sup>1,2</sup>,
  <a href="https://koh.pw/">Pang Wei Koh</a><sup>1</sup>
</p>
<p align="center">
  <sup>1</sup>University of Washington &nbsp; <sup>2</sup>Meta Superintelligence Labs &nbsp; <sup>3</sup>MIT &nbsp; <sup>4</sup>Trillium Labs
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2609.37725"><img src="https://img.shields.io/badge/arXiv-2609.37725-b31b1b.svg" alt="arXiv"></a>
  <a href="https://x.com/RulinShao/status/2105282444270448647"><img src="https://img.shields.io/badge/Twitter-thread-1DA1F2.svg?logo=x&logoColor=white" alt="Twitter"></a>
</p>

<p align="center"><img src="assets/teaser.png" width="100%" alt="Context Language Models"></p>

We introduce **Context Language Models (CLMs)**, language models that natively manage their own
context. We implement this by treating the **context as a file** and allowing the model to make
unrestricted updates to this file. This allows the model to learn what is most important to
maintain in context, and naturally extends to multi-agent systems where multiple agent
contexts coexist as files.

- **Zero-shot.** Building CLMs zero-shot with existing models outperforms SOTA
  context-management strategies across a variety of tasks: 11.4% higher accuracy with 21.5%
  fewer FLOPs on BrowseComp-Plus, 5% higher scores with 59% fewer FLOPs on 12-hour EdgeBench,
  and 65% greater improvement with the same compute on a 24-hour multi-repository agent-swarm
  task.
- **In-context learning.** We show that CLMs can be steered with natural-language
  instructions evolved through a standard skill-optimization loop, improving held-out
  accuracy by up to 35.9 points on a context-management task while reducing compute.
- **Reinforcement learning.** We also introduce an online reinforcement learning method for
  CLMs, improving Qwen3.5-9B performance on BrowseComp-Plus by 47.6% while using 12% fewer
  FLOPs.
- **Efficient serving.** A context edit changes the prompt in the middle, where standard
  prefix caching must re-prefill everything after the first mismatch. We release
  [Suffix Cache Reuse](suffix_cache_reuse/) for SGLang and vLLM: it keeps the cached states
  of every surviving token and re-prefills only the inserted text, matching standard serving
  on BrowseComp-Plus with 65.5% of its prefix-reuse FLOPs. See the
  [blog post](https://wai-org.com/blog/clm/) for a deep dive.

<p align="center"><img src="suffix_cache_reuse/assets/scr_teaser.svg" width="100%" alt="Suffix Cache Reuse: after an edit replaces B with B′, A is reused as a prefix, only B′ is prefilled, and the cache of C moves to its new positions"></p>

## Day 1 Support

CLM for [Pi](https://github.com/earendil-works/pi):

```sh
pi install npm:@lolipopshock/pi-clm
```

Community port for [OpenCode](https://opencode.ai) (not maintained by the CLM authors),
[opencode-clm](https://github.com/bcmyguest/opencode-clm):

```sh
opencode plugin opencode-clm
```

## Getting started

Run the minimal CLM agent on any [Harbor](https://github.com/laude-institute/harbor) task:

```bash
pip install -e .
clm-harbor run -p <harbor-task> -a clm-minimal -m openai/<model> \
  --agent-kwarg api_base=http://localhost:8000/v1
```

`clm-harbor` is the Harbor CLI with CLM available as `-a clm-minimal`. See
[`clm/clm_harness`](clm/clm_harness/) for configuration and serving.

## Repository

| | |
|---|---|
| [`clm/clm_harness`](clm/clm_harness/) | CLMs implemented in [Harbor](https://github.com/laude-institute/harbor) |
| [`clm/clm_icl`](clm/clm_icl/) | In-context learning for CLMs |
| [`clm/clm_rl`](clm/clm_rl/) | Reinforcement learning for CLMs |
| [`clm/clm_contextbench`](clm/clm_contextbench/) | CLMs on ContextBench |
| [`clm/clm_harness/deep_research_tools`](clm/clm_harness/deep_research_tools/) | Search tools for deep research and the BrowseComp-Plus reproduction: retrieval service, runner, grader |
| [`suffix_cache_reuse`](suffix_cache_reuse/) | Suffix Cache Reuse for CLM efficient serving: overview and results |
| [`suffix_cache_reuse/sglang`](suffix_cache_reuse/sglang/) | Suffix Cache Reuse for SGLang |
| [`suffix_cache_reuse/vllm`](suffix_cache_reuse/vllm/) | Suffix Cache Reuse for vLLM |

## ContextBench

[ContextBench](https://github.com/RulinShao/ContextBench) measures what an agent keeps, updates,
and offloads when its input does not fit in its context window. The tasks are also on Hugging Face
at [context-language-model/ContextBench](https://huggingface.co/datasets/context-language-model/ContextBench).
Run CLM on all of them with [Harbor](https://github.com/laude-institute/harbor) in one line
(see [`clm/clm_contextbench`](clm/clm_contextbench/)):

```bash
harbor jobs start --repo RulinShao/ContextBench -d contextbench \
  -a clm_contextbench:ClmStream -m openai/<model> --agent-kwarg api_base=http://localhost:8000/v1
```

## Reproducing the BrowseComp-Plus results

[`clm/clm_harness/deep_research_tools/browsecomp_plus`](clm/clm_harness/deep_research_tools/browsecomp_plus/) runs `ClmAgent` on the 830 BrowseComp-Plus questions with
Qwen3.6-27B, the settings of [`configs/bcp.yaml`](clm/clm_harness/configs/bcp.yaml) (100 task
steps, 28,672-token context budget) and a Qwen3.5-27B judge. The agent searches the corpus with
the zero-shot search tools in [`acm/`](clm/clm_harness/deep_research_tools/acm/), served by the
shared retrieval service; the [`deep_research_tools` README](clm/clm_harness/deep_research_tools/README.md)
describes both search-tool sets. See the
[BrowseComp-Plus README](clm/clm_harness/deep_research_tools/browsecomp_plus/README.md) for details.

```bash
pip install -e ".[hf]" requests huggingface_hub pyarrow
pip install faiss-cpu sentence-transformers torch    # search service
python clm/clm_harness/deep_research_tools/browsecomp_plus/prepare_data.py --out bcp_data    # questions, corpus, prebuilt index

# 1. serve the model
python -m sglang.launch_server --model-path Qwen/Qwen3.6-27B --served-model-name qwen36-27b \
  --host 127.0.0.1 --port 30000 --tp-size 1 --mem-fraction-static 0.75 \
  --context-length 65536 --chunked-prefill-size 512 --tool-call-parser qwen3_coder
# 2. start the search service and run the questions
API_BASE=http://127.0.0.1:30000/v1 DATA_DIR=bcp_data OUT=runs/bcp_clm NUM_SHARDS=6 \
  clm/clm_harness/deep_research_tools/browsecomp_plus/run_bcp.sh
# 3. serve the judge (after the run)
vllm serve Qwen/Qwen3.5-27B --served-model-name qwen35-27b-judge --host 127.0.0.1 --port 8001 \
  --max-model-len 65536 --language-model-only --enable-prefix-caching
# 4. grade
python clm/clm_harness/deep_research_tools/browsecomp_plus/grade_bcp.py --results runs/bcp_clm/results/strict \
  --questions bcp_data/questions.json \
  --judge-endpoint http://127.0.0.1:8001/v1 --judge-model qwen35-27b-judge --out runs/bcp_clm/eval
```

Two runs of this code scored 485/830 = 58.4 % and 477/830 = 57.5 %; two runs of the same setup
differ by about 1.4 points (one standard deviation). A full run takes about 23 H200 GPU-hours
(for example 8 GPUs for 3 hours, each with its own model server, search service and 6 runner
processes), plus about half an hour of one GPU for grading.

## Citation

If you find our work helpful, we would appreciate it if you could cite our paper:

```bibtex
@article{shao2026context,
  title   = {Context Language Models},
  author  = {Shao, Rulin and Shen, Shannon Zejiang and Yin, Junjie Oscar and Li, Yuetai and
             Wang, Minheng and Ivison, Hamish and Poovendran, Radha and Lambert, Nathan and
             Xiao, Teng and Lewis, Mike and Yih, Wen-tau and Zettlemoyer, Luke and Koh, Pang Wei},
  journal = {arXiv preprint arXiv:2609.37725},
  year    = {2026}
}
```

## License

This project is licensed under [CC BY-NC 4.0](LICENSE). See also [NOTICE](NOTICE).
