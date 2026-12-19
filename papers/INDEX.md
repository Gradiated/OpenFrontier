# Browse the papers

Pick a question or jump straight to its Python implementation. Run `uv run verify.py dr-grpo` from the repository root, replacing `dr-grpo` with the folder you want. A † marks a reduced study of one part of a larger system. Each README explains the scope.

[Training guide](README.md) · [Citation index](CITATIONS.md) · [Environments](../environments/) · [Benchmarks](../benchmarks/)

[Reinforcement learning](#reinforcement-learning) · [Preference learning](#preference-learning) · [Instruction tuning](#instruction-tuning) · [Distillation](#distillation) · [Reasoning](#reasoning) · [Agent training](#agent-training) · [Data generation](#data-generation)

## Reinforcement learning

| Paper | Question | Python |
| --- | --- | --- |
| [DeepScaleR](deepscaler/) † | When should the model get more room to think? | [`deepscaler`](deepscaler/train.py) |
| [REINFORCE++](reinforce-plus-plus/) † | Should every question have its own reward scale? | [`reinforce-plus-plus`](reinforce-plus-plus/train.py) |
| [Beyond the 80/20 Rule](high-entropy/) † | Which tokens deserve a gradient? | [`high-entropy`](high-entropy/train.py) |
| [CISPO](cispo/) | What happens to a token outside the clip range? | [`cispo`](cispo/train.py) |
| [DAPO](dapo/) | What if an entire group gets the same score? | [`dapo`](dapo/train.py) |
| [DeepSeek-R1-Zero](r1-zero/) | Can you reward the answer without grading every step? | [`r1-zero`](r1-zero/train.py) |
| [Dr. GRPO](dr-grpo/) | Why do wrong answers get longer? | [`dr-grpo`](dr-grpo/train.py) |
| [GRPO](grpo/) | Which answers teach the model something? | [`grpo`](grpo/train.py) |
| [GSPO](gspo/) | Should a whole answer be clipped together? | [`gspo`](gspo/train.py) |
| [Kimi k1.5](kimi-k1-5/) † | Can a long solution teach a shorter one? | [`kimi-k1-5`](kimi-k1-5/train.py) |
| [L1](l1/) | Can a model learn to aim for a length? | [`l1`](l1/train.py) |
| [Large Language Models Can Self-Improve](self-improve/) | Can agreement stand in for an answer key? | [`self-improve`](self-improve/train.py) |
| [Open-Reasoner-Zero](open-reasoner-zero/) † | What changes if you stop comparing siblings? | [`open-reasoner-zero`](open-reasoner-zero/train.py) |
| [RAFT](raft/) | How much can you learn by keeping just the winner? | [`raft`](raft/train.py) |
| [Reasoning Beyond the Base Model?](rlvr-capacity/) † | Did training teach a solution or make it easier to sample? | [`rlvr-capacity`](rlvr-capacity/train.py) |
| [ReST](rest/) | What happens if the model studies its own best attempts? | [`rest`](rest/train.py) |
| [ReST-EM](rest-em/) | Which solutions deserve a second pass? | [`rest-em`](rest-em/train.py) |
| [RLOO](rloo/) | How much better was this answer than its peers? | [`rloo`](rloo/train.py) |
| [SCoRe](self-correction/) | What should a model do when its first answer was already right? | [`self-correction`](self-correction/train.py) |
| [SFT Memorizes, RL Generalizes](sft-vs-rl/) | What happens when the test questions look different? | [`sft-vs-rl`](sft-vs-rl/train.py) |
| [STaR](star/) | What can a model learn from a problem it missed? | [`star`](star/train.py) |
| [The Entropy Mechanism](entropy-mechanism/) † | Which updates make the next answer more predictable? | [`entropy-mechanism`](entropy-mechanism/train.py) |
| [VAPO](vapo/) | Can a partial solution predict the final reward? | [`vapo`](vapo/train.py) |

## Preference learning

| Paper | Question | Python |
| --- | --- | --- |
| [AlpacaFarm](alpacafarm/) † | How much does the simulated reviewer matter? | [`alpacafarm`](alpacafarm/train.py) |
| [ArmoRM](armo-rm/) † | Can a question decide which reward matters most? | [`armo-rm`](armo-rm/train.py) |
| [BeaverTails](beavertails/) † | What gets lost inside a single safety score? | [`beavertails`](beavertails/train.py) |
| [Contrastive Preference Optimization](cpo/) | Can one changed word teach a translator? | [`cpo`](cpo/train.py) |
| [Direct Preference Optimization](dpo/) | What can you learn from two answers to one question? | [`dpo`](dpo/train.py) |
| [Fine-Grained Human Feedback](fine-grained-rlhf/) † | Which part of an answer needs a correction? | [`fine-grained-rlhf`](fine-grained-rlhf/train.py) |
| [Fine-Tuning Language Models from Human Preferences](fine-tuning-preferences/) † | How far should feedback move the model? | [`fine-tuning-preferences`](fine-tuning-preferences/train.py) |
| [Helpful and Harmless RLHF](hh-rlhf/) † | Would a reviewer choose the useful answer or the cautious one? | [`hh-rlhf`](hh-rlhf/train.py) |
| [Identity Preference Optimization](ipo/) | What happens when the same answer always wins? | [`ipo`](ipo/train.py) |
| [InstructGPT](instructgpt/) † | How do you teach a model which answer a person would pick? | [`instructgpt`](instructgpt/train.py) |
| [Iterative Reasoning Preference Optimization](irpo/) | Why compare two solutions from the same model? | [`irpo`](irpo/train.py) |
| [JudgeLM](judgelm/) | Does the judge prefer the first answer? | [`judgelm`](judgelm/train.py) |
| [KTO](kto/) | What if you only have a thumbs-up or a thumbs-down? | [`kto`](kto/train.py) |
| [Learning to Summarize from Human Feedback](summarize-feedback/) † | Can an accurate summary lose to a fluent mistake? | [`summarize-feedback`](summarize-feedback/train.py) |
| [MeZO](mezo/) † | What can two forward evaluations tell you? | [`mezo`](mezo/train.py) |
| [Negative Preference Optimization](npo/) | How hard should a model push down a response it has already forgotten? | [`npo`](npo/train.py) |
| [ORPO](orpo/) | What if the preferred answer becomes less likely too? | [`orpo`](orpo/train.py) |
| [Reward Overoptimization](reward-overoptimization/) † | Can more samples make the chosen answer worse? | [`reward-overoptimization`](reward-overoptimization/train.py) |
| [RLAIF vs. RLHF](rlaif/) † | How often does an AI reviewer change the training target? | [`rlaif`](rlaif/train.py) |
| [RLHF Generalisation and Diversity](rlhf-diversity/) † | Do more helpful answers also sound more alike? | [`rlhf-diversity`](rlhf-diversity/train.py) |
| [RRHF](rrhf/) | When should a ranking loss stop pushing? | [`rrhf`](rrhf/train.py) |
| [Safe RLHF](safe-rlhf/) † | When should the model give up a little utility? | [`safe-rlhf`](safe-rlhf/train.py) |
| [Self-Rewarding Language Models](self-rewarding/) † | Can a model improve using its own verdicts? | [`self-rewarding`](self-rewarding/train.py) |
| [SimPO](simpo/) | Why should a longer answer start behind? | [`simpo`](simpo/train.py) |
| [SLiC-HF](slic-hf/) | How large a lead is enough? | [`slic-hf`](slic-hf/train.py) |
| [SPIN](spin/) | Who should write the losing answer? | [`spin`](spin/train.py) |
| [TÜLU 3](tulu-3/) | What changes after a model learns to follow instructions? | [`tulu-3`](tulu-3/train.py) |
| [UltraFeedback](ultrafeedback/) | Should you keep a pair when both answers are bad? | [`ultrafeedback`](ultrafeedback/train.py) |
| [Weak-to-Strong Generalization](weak-to-strong/) † | Can the student beat the labels it was given? | [`weak-to-strong`](weak-to-strong/train.py) |
| [Zephyr](zephyr/) | Why train on a conversation before comparing answers? | [`zephyr`](zephyr/train.py) |

## Instruction tuning

| Paper | Question | Python |
| --- | --- | --- |
| [AlpaGasus](alpagasus/) | What if half the demonstrations are dragging the model down? | [`alpagasus`](alpagasus/train.py) |
| [Aya](aya/) † | Does another language help with the same instruction? | [`aya`](aya/train.py) |
| [FLAN](flan/) | Can a model recognize a task it has never seen? | [`flan`](flan/train.py) |
| [Instruction Following Difficulty](ifd/) | How much does the question help predict its answer? | [`ifd`](ifd/train.py) |
| [Instruction Tuning with GPT-4](gpt4-instructions/) | What if you keep the questions and change the teacher? | [`gpt4-instructions`](gpt4-instructions/train.py) |
| [InstructUIE](instructuie/) † | Can one model read several annotation schemes? | [`instructuie`](instructuie/train.py) |
| [LESS](less/) † | Which examples push in the direction of a target task? | [`less`](less/train.py) |
| [LIMA](lima/) | How much can a handful of good answers teach? | [`lima`](lima/train.py) |
| [OctoPack](octopack/) † | What if a commit message is already an instruction? | [`octopack`](octopack/train.py) |
| [OpenAssistant Conversations](openassistant/) | Which parts of a conversation should the model learn to write? | [`openassistant`](openassistant/train.py) |
| [Recursively Summarizing Books](recursive-summarization/) † | What survives a second round of summarization? | [`recursive-summarization`](recursive-summarization/train.py) |
| [Scaling Instruction-Finetuned Language Models](flan-t5/) | Does teaching explanations hurt short answers? | [`flan-t5`](flan-t5/train.py) |
| [Super-NaturalInstructions](super-natural-instructions/) | What information belongs in a task definition? | [`super-natural-instructions`](super-natural-instructions/train.py) |
| [T0](t0/) | How much does the wording of a prompt matter? | [`t0`](t0/train.py) |
| [The Flan Collection](flan-collection/) | Can a task teach something in reverse? | [`flan-collection`](flan-collection/train.py) |
| [Tülu](tulu/) † | What changes when the training mix gets broader? | [`tulu`](tulu/train.py) |

## Distillation

| Paper | Question | Python |
| --- | --- | --- |
| [GKD](gkd/) | Who should write the training answers? | [`gkd`](gkd/train.py) |
| [MiniLLM](minillm/) | Where does the student disagree with its teacher? | [`minillm`](minillm/train.py) |
| [SDFT](sdft/) | Can a student learn from hints it never sees? | [`sdft`](sdft/train.py) |

## Reasoning

| Paper | Question | Python |
| --- | --- | --- |
| [DeepSeek-Prover-V2](deepseek-prover-v2/) † | Does an intermediate lemma help finish a proof? | [`deepseek-prover-v2`](deepseek-prover-v2/train.py) |
| [Distilling Step-by-Step](distill-step-by-step/) | Should a student always have to show its work? | [`distill-step-by-step`](distill-step-by-step/train.py) |
| [Generative Verifiers](generative-verifiers/) | Can a verifier explain its verdict? | [`generative-verifiers`](generative-verifiers/train.py) |
| [Let’s Verify Step by Step](process-supervision/) | Where did the solution first go wrong? | [`process-supervision`](process-supervision/train.py) |
| [LIMO](limo/) | How much reasoning can a small set of solutions teach? | [`limo`](limo/train.py) |
| [Math-Shepherd](math-shepherd/) † | How would you grade one step without a teacher? | [`math-shepherd`](math-shepherd/train.py) |
| [OmegaPRM](automatic-process-supervision/) † | Can you locate the first mistake with fewer samples? | [`automatic-process-supervision`](automatic-process-supervision/train.py) |
| [OpenThoughts](openthoughts/) | What should go into a reasoning dataset? | [`openthoughts`](openthoughts/train.py) |
| [Orca](orca/) | What does an explanation trace add? | [`orca`](orca/train.py) |
| [Quiet-STaR](quiet-star/) † | Does thinking first make the next words easier to predict? | [`quiet-star`](quiet-star/train.py) |
| [Qwen2.5-Math](qwen-math/) † | Can a model improve the examples it trains on? | [`qwen-math`](qwen-math/train.py) |
| [ReST-MCTS*](rest-mcts/) † | Which branch deserves the next rollout? | [`rest-mcts`](rest-mcts/train.py) |
| [rStar-Math](rstar-math/) † | Would you rather rank two steps or assign each one a grade? | [`rstar-math`](rstar-math/train.py) |
| [s1](s1/) | What does a reasoning trace teach beyond the answer? | [`s1`](s1/train.py) |
| [Scaling Mathematical Reasoning](math-scaling/) † | How much does the next worked example buy? | [`math-scaling`](math-scaling/train.py) |
| [Self-Distilled Reasoner](self-distilled-reasoner/) † | What does the teacher see that the student misses? | [`self-distilled-reasoner`](self-distilled-reasoner/train.py) |
| [Teaching Small Language Models to Reason](teach-reasoning/) | Does the order of the solution matter? | [`teach-reasoning`](teach-reasoning/train.py) |

## Agent training

| Paper | Question | Python |
| --- | --- | --- |
| [ReAct](react/) † | Does explaining a lookup help an agent find the next clue? | [`react`](react/train.py) |
| [SWE-Gym](swe-gym/) † | Which repair attempts should a coding agent study? | [`swe-gym`](swe-gym/train.py) |
| [Absolute Zero](absolute-zero/) † | Can a solver make its own homework? | [`absolute-zero`](absolute-zero/train.py) |
| [Memory-R1](memory-r1/) † | Which detail belongs in memory? | [`memory-r1`](memory-r1/train.py) |
| [RAGEN](ragen/) † | Can a short game teach recovery from a wrong move? | [`ragen`](ragen/train.py) |
| [ReSearch](research-rl/) † | What happens when search becomes a step in the solution? | [`research-rl`](research-rl/train.py) |
| [ReTool](retool/) † | When is it worth calling a calculator? | [`retool`](retool/train.py) |
| [Search-R1](search-r1/) † | Can the right answer teach a model what to search for? | [`search-r1`](search-r1/train.py) |
| [Toolformer](toolformer/) † | How can the model tell whether a tool helped? | [`toolformer`](toolformer/train.py) |
| [WebGPT](webgpt/) † | Can a reader check where an answer came from? | [`webgpt`](webgpt/train.py) |
| [WebThinker](webthinker/) † | What makes a useful research note? | [`webthinker`](webthinker/train.py) |

## Data generation

| Paper | Question | Python |
| --- | --- | --- |
| [Baize](baize/) | Where does a good follow-up question come from? | [`baize`](baize/train.py) |
| [Constitutional AI](constitutional-ai/) | What happens between a draft and a revision? | [`constitutional-ai`](constitutional-ai/train.py) |
| [Dromedary](dromedary/) | Can a model learn a rule you leave out of the prompt? | [`dromedary`](dromedary/train.py) |
| [Self-Instruct](self-instruct/) | How far can a few seed instructions take you? | [`self-instruct`](self-instruct/train.py) |
| [Unnatural Instructions](unnatural-instructions/) | How many ways can you ask for the same thing? | [`unnatural-instructions`](unnatural-instructions/train.py) |
| [WizardCoder](wizardcoder/) † | Can a small coding exercise grow a second constraint? | [`wizardcoder`](wizardcoder/train.py) |
| [WizardLM](wizardlm/) | Can you make a dataset harder without changing its subject? | [`wizardlm`](wizardlm/train.py) |
| [WizardMath](wizardmath/) | Can the model write a harder version of its homework? | [`wizardmath`](wizardmath/train.py) |
