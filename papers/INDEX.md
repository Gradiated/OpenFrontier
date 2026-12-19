# Browse the papers

Pick a question or jump straight to its Python implementation. Run `uv run verify.py dr-grpo` from the repository root, replacing `dr-grpo` with the folder you want. A † marks a reduced study of one part of a larger system. Each README explains the scope.

[Training guide](README.md) · [Citation index](CITATIONS.md) · [Datasets](../datasets/) · [Environments](../environments/) · [Benchmarks](../benchmarks/)

[Reinforcement learning](#reinforcement-learning) · [Preference learning](#preference-learning) · [Instruction tuning](#instruction-tuning) · [Distillation](#distillation) · [Reasoning](#reasoning) · [Agent training](#agent-training) · [Data generation](#data-generation)

## Reinforcement learning

| Paper | Question | Python |
| --- | --- | --- |
| [ARTIST](artist/) † | Can a calculator call learn from the final answer alone? | [`artist`](artist/train.py) |
| [Self-Training with DPO](self-training-dpo/) † | Can a failed attempt improve self-training? | [`self-training-dpo`](self-training-dpo/train.py) |
| [Concise Self-Training](concise-self-training/) † | Which of the model’s own solutions should it imitate? | [`concise-self-training`](concise-self-training/train.py) |
| [Pre-PPO](pre-ppo/) † | How diverse are the answers before the first update? | [`pre-ppo`](pre-ppo/train.py) |
| [Competence-Difficulty Alignment](cdas/) † | Can the next batch target the edge of current ability? | [`cdas`](cdas/train.py) |
| [Exploration and Clipping Bias](spurious-clipping/) † | Can a reward unrelated to correctness still move the policy? | [`spurious-clipping`](spurious-clipping/train.py) |
| [Negative-Only Policy Optimization](nopo/) † | What if a verifier can prove failure but cannot prove success? | [`nopo`](nopo/train.py) |
| [Soft Trust Regions](pspo/) † | Can the gradient survive a large policy change? | [`pspo`](pspo/train.py) |
| [Length-Unbiased Sequence Policy Optimization](luspo/) † | How much influence does a long sequence get after taking a geometric mean? | [`luspo`](luspo/train.py) |
| [Clip-Low and Clip-High](clip-low/) † | Which side of the clipping interval matters for exploration? | [`clip-low`](clip-low/train.py) |
| [Group Adaptive Clipping](gapo/) † | Should a rare success get a wider trust region? | [`gapo`](gapo/train.py) |
| [SWE-RL](swe-rl/) † | How much credit should a nearly correct patch earn? | [`swe-rl`](swe-rl/train.py) |
| [Memory-Enhanced Reward Shaping](meds/) † | Should a repeated mistake receive the same feedback twice? | [`meds`](meds/train.py) |
| [Walk Before You Run](walk-before-run/) † | When should brevity start to matter? | [`walk-before-run`](walk-before-run/train.py) |
| [iGRPO](igrpo/) † | Can the best draft make a second attempt better? | [`igrpo`](igrpo/train.py) |
| [Length-Aware Sampling](lspo/) † | Could the model’s own response length guide the next update? | [`lspo`](lspo/train.py) |
| [Group Filtered Policy Optimization](gfpo/) † | What if we sample more answers and train on fewer? | [`gfpo`](gfpo/train.py) |
| [ThinkPrune](thinkprune/) † | Can a trained reasoner learn to finish with less space? | [`thinkprune`](thinkprune/train.py) |
| [Online Difficulty Filtering](online-difficulty/) † | Why train on a question the policy always solves? | [`online-difficulty`](online-difficulty/train.py) |
| [LIMR](limr/) † | Which questions are worth a second training pass? | [`limr`](limr/train.py) |
| [Frugal Reasoning](frugal-reasoning/) † | Can easy problems keep the model concise? | [`frugal-reasoning`](frugal-reasoning/train.py) |
| [Two-Rollout GRPO](two-grpo/) † | How small can a useful group be? | [`two-grpo`](two-grpo/train.py) |
| [One-Shot RLVR](one-shot-rlvr/) † | How much can one question teach? | [`one-shot-rlvr`](one-shot-rlvr/train.py) |
| [Search-P1](search-p1/) † | Can an unsuccessful search still make a useful first move? | [`search-p1`](search-p1/train.py) |
| [How Far Can Unsupervised RLVR Scale?](unsupervised-rlvr/) † | What does the model learn by agreeing with itself? | [`unsupervised-rlvr`](unsupervised-rlvr/train.py) |
| [Test-Time Reinforcement Learning](ttrl/) † | Can votes replace an answer key? | [`ttrl`](ttrl/train.py) |
| [Overconfident Errors](overconfident-errors/) † | Should two incorrect answers receive the same correction? | [`overconfident-errors`](overconfident-errors/train.py) |
| [Back to Basics in RL Exploration](exploration-confidence/) † | How much should we reinforce an answer the policy already expects? | [`exploration-confidence`](exploration-confidence/train.py) |
| [SimpleRL-Zoo](simplerl/) † | What does a formatting bonus buy? | [`simplerl`](simplerl/train.py) |
| [Concise Reasoning via RL](concise-rl/) † | Can a correct answer earn more by ending earlier? | [`concise-rl`](concise-rl/train.py) |
| [Adaptive Effort Control](e1/) † | What does using half as much effort mean on an easy question? | [`e1`](e1/train.py) |
| [GRPO-LEAD](grpo-lead/) † | Which problems should receive the strongest pressure to shorten answers? | [`grpo-lead`](grpo-lead/train.py) |
| [Decoupled Reward Policy Optimization](drpo-length/) † | Can a correct answer be penalized for being long? | [`drpo-length`](drpo-length/train.py) |
| [Stable RL for Efficient Reasoning](stable-efficient-rl/) † | When is it safe to reward brevity? | [`stable-efficient-rl`](stable-efficient-rl/train.py) |
| [LASER](laser/) † | Should a hard cutoff move with the model? | [`laser`](laser/train.py) |
| [ShorterBetter](shorterbetter/) † | How short can a correct derivation be for this problem? | [`shorterbetter`](shorterbetter/train.py) |
| [SEED-GRPO](seed-grpo/) † | Should a scattered set of answers move the policy as much as a consensus? | [`seed-grpo`](seed-grpo/train.py) |
| [Pass@k Training](pass-at-k/) † | If two answers are already correct, how much is a third worth? | [`pass-at-k`](pass-at-k/train.py) |
| [MC-GRPO](mc-grpo/) † | Does a single outlier move the baseline? | [`mc-grpo`](mc-grpo/train.py) |
| [F-GRPO](f-grpo/) † | How much should a rare correct answer count? | [`f-grpo`](f-grpo/train.py) |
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
| [OLMo 2](olmo-2/) † | What does preference tuning add after instruction tuning? | [`olmo-2`](olmo-2/train.py) |
| [Tuna](tuna/) † | Can feedback teach more than the winning response? | [`tuna`](tuna/train.py) |
| [RM-R1](rm-r1/) † | How can we tell whether a judge prefers the first reply by default? | [`rm-r1`](rm-r1/train.py) |
| [GuardReasoner](guardreasoner/) † | Does naming a privacy issue help the model flag bad advice? | [`guardreasoner`](guardreasoner/train.py) |
| [Unified Fine-Tuning](uft/) † | Can a demonstration and a comparison share one update? | [`uft`](uft/train.py) |
| [Insights into Alignment](sft-before-dpo/) † | Is the first supervised step worth its budget? | [`sft-before-dpo`](sft-before-dpo/train.py) |
| [Multi-Negative DPO](multi-negative-dpo/) † | What does a single negative leave out? | [`multi-negative-dpo`](multi-negative-dpo/train.py) |
| [Finding the Sweet Spot](sweet-spot/) † | Is the very worst answer too easy to beat? | [`sweet-spot`](sweet-spot/train.py) |
| [RS-DPO](rs-dpo/) † | Which pairs are worth keeping after sampling? | [`rs-dpo`](rs-dpo/train.py) |
| [Teaching with Lies](teaching-with-lies/) † | Should obvious errors come first? | [`teaching-with-lies`](teaching-with-lies/train.py) |
| [Unpacking DPO and PPO](unpacking-dpo/) † | How much of a gain could come from the pairs alone? | [`unpacking-dpo`](unpacking-dpo/train.py) |
| [sDPO](sequential-dpo/) † | What if the policy sees only half of the comparisons at a time? | [`sequential-dpo`](sequential-dpo/train.py) |
| [Implicit Reward as the Bridge](implicit-reward-bridge/) † | What if a preference update sees only the winner? | [`implicit-reward-bridge`](implicit-reward-bridge/train.py) |
| [Length-Regularized DPO](ilr-dpo/) † | Should a longer answer have to justify each additional token? | [`ilr-dpo`](ilr-dpo/train.py) |
| [Triple Preference Optimization](tpo/) † | What can an expert target add to a ranking? | [`tpo`](tpo/train.py) |
| [Multi-Objective DPO](modpo/) † | How much helpfulness should a privacy gain cost? | [`modpo`](modpo/train.py) |
| [Mask-DPO](mask-dpo/) † | What if an entire sentence is penalized for a single bad fact? | [`mask-dpo`](mask-dpo/train.py) |
| [ThinkPO](thinkpo/) † | Can a short correct answer be a negative example? | [`thinkpo`](thinkpo/train.py) |
| [Step-Controlled DPO](scdpo/) † | Does the position of an error matter? | [`scdpo`](scdpo/train.py) |
| [Step-DPO](step-dpo/) † | Where did the two calculations first disagree? | [`step-dpo`](step-dpo/train.py) |
| [SLIME](slime-preference/) † | Should the rejected answer be allowed to disappear? | [`slime-preference`](slime-preference/train.py) |
| [Margin-Adaptive DPO](margin-adaptive-dpo/) † | What if each pair had its own temperature? | [`margin-adaptive-dpo`](margin-adaptive-dpo/train.py) |
| [Gamma-PO](gamma-po/) † | Should every pair aim for the same gap? | [`gamma-po`](gamma-po/train.py) |
| [Posterior Label Correction](plc-dpo/) † | Should an ambiguous pair count as a tie? | [`plc-dpo`](plc-dpo/train.py) |
| [SFT as an Adversarial Regularizer](adversarial-sft/) † | Can supervised examples restrain reward maximization? | [`adversarial-sft`](adversarial-sft/train.py) |
| [DPO-Shift](dpo-shift/) † | What changes if the loser has less leverage? | [`dpo-shift`](dpo-shift/train.py) |
| [Understanding Reference Policies](reference-policies/) † | What does a frozen reference contribute? | [`reference-policies`](reference-policies/train.py) |
| [Cal-DPO](cal-dpo/) † | Would the model assign the same score to two equally good answers? | [`cal-dpo`](cal-dpo/train.py) |
| [Binary Classifier Optimization](bco/) † | Can a classifier learn from each response separately? | [`bco`](bco/train.py) |
| [EXO](exo/) † | Does reversing the divergence change a preference update? | [`exo`](exo/train.py) |
| [Noise Contrastive Alignment](nca/) † | What if a pair needs both absolute and relative feedback? | [`nca`](nca/train.py) |
| [Self-Play Preference Optimization](sppo/) † | How far should each side of a pair move? | [`sppo`](sppo/train.py) |
| [DPO-Positive](dpop/) † | Can the chosen answer lose probability while the margin improves? | [`dpop`](dpop/train.py) |
| [DiscoPOP](discopop/) † | Can the reward gap choose the loss? | [`discopop`](discopop/train.py) |
| [Anchored Preference Optimization](apo/) † | Should both answers become less likely? | [`apo`](apo/train.py) |
| [Distributional Preference Alignment](aot/) † | Do the weakest winners still beat the weakest losers? | [`aot`](aot/train.py) |
| [Robust DPO](robust-dpo/) † | What if one preference in ten is backwards? | [`robust-dpo`](robust-dpo/train.py) |
| [RSO](rso/) † | When has a preference pair taught us enough? | [`rso`](rso/train.py) |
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
| [Task-centric instruction augmentation](tcia/) † | Can you change the constraints while preserving the task? | [`tcia`](tcia/train.py) |
| [Large-scale data selection](selection-at-scale/) † | Does filtering help as you increase the fraction you keep? | [`selection-at-scale`](selection-at-scale/train.py) |
| [Rethinking data selection at scale](random-selection/) † | Can sorting by length beat a random sample? | [`random-selection`](random-selection/train.py) |
| [DEITA](deita/) † | How many top-scoring examples ask for the same skill? | [`deita`](deita/train.py) |
| [Data selection via importance resampling](dsir/) † | Can word counts steer a training set toward a downstream task? | [`dsir`](dsir/train.py) |
| [ZIP-FIT](zip-fit/) † | Which examples compress well alongside a target instruction? | [`zip-fit`](zip-fit/train.py) |
| [Platypus](platypus/) † | What does a near-duplicate cost under a fixed data budget? | [`platypus`](platypus/train.py) |
| [Towards Understanding Sycophancy](sycophancy/) † | Will the student change its answer when a user sounds confident? | [`sycophancy`](sycophancy/train.py) |
| [Qwen · multilingual instruction mixing](qwen/) † | How does the sampling distribution change exposure to different languages? | [`qwen`](qwen/train.py) |
| [Llama 3 · rejection sampling](llama-3/) † | Does a judge pick better targets than a random draw? | [`llama-3`](llama-3/train.py) |
| [Llama 2 · Ghost Attention](llama-2/) † | How do you teach a model to remember a style request two turns later? | [`llama-2`](llama-2/train.py) |
| [UltraChat](ultrachat/) † | Can a follow-up teach the model to use an earlier answer? | [`ultrachat`](ultrachat/train.py) |
| [Format consistency](format-consistency/) † | How much does a consistent prompt wrapper matter? | [`format-consistency`](format-consistency/train.py) |
| [CoEdIT](coedit/) † | Is rewriting a bad summary easier to teach than writing a new one? | [`coedit`](coedit/train.py) |
| [A Pinch of Multilinguality](pinch/) † | How many translated instructions does a student need? | [`pinch`](pinch/train.py) |
| [OpenChat](openchat/) † | Can a quality tag make imperfect answers useful? | [`openchat`](openchat/train.py) |
| [Instruction data scaling](instruction-scaling/) † | Would four more questions help more than repeating the same four? | [`instruction-scaling`](instruction-scaling/train.py) |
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
| [Stronger Models Are Not Stronger Teachers](teacher-compatibility/) † | Does the same teacher suit every base model? | [`teacher-compatibility`](teacher-compatibility/train.py) |
| [GRAPE](grape/) † | What if the student picks which teacher answer to imitate? | [`grape`](grape/train.py) |
| [GKD](gkd/) | Who should write the training answers? | [`gkd`](gkd/train.py) |
| [MiniLLM](minillm/) | Where does the student disagree with its teacher? | [`minillm`](minillm/train.py) |
| [SDFT](sdft/) | Can a student learn from hints it never sees? | [`sdft`](sdft/train.py) |

## Reasoning

| Paper | Question | Python |
| --- | --- | --- |
| [Scaling Reasoning, Losing Control](reasoning-control/) † | Can a model learn to show its work and still obey a request for one number? | [`reasoning-control`](reasoning-control/train.py) |
| [Learning to reason from demonstrations](reasoning-demonstrations/) † | How few worked examples can teach the form of a proof check? | [`reasoning-demonstrations`](reasoning-demonstrations/train.py) |
| [DeepSeek-Prover V1.5](deepseek-prover-v15/) † | Can a prover finish a proof from a useful prefix? | [`deepseek-prover-v15`](deepseek-prover-v15/train.py) |
| [DeepSeek-Prover](deepseek-prover/) † | Can one proof supply a second theorem to practice? | [`deepseek-prover`](deepseek-prover/train.py) |
| [Skywork-Math](skywork-math/) † | What does one more arithmetic subproblem buy? | [`skywork-math`](skywork-math/train.py) |
| [CoT-Self-Instruct](cot-self-instruct/) † | Can a solution teach a model to write the question? | [`cot-self-instruct`](cot-self-instruct/train.py) |
| [Reasoning Patterns and Generalization](reasoning-patterns/) † | Do different reasoning patterns teach different habits on identical problems? | [`reasoning-patterns`](reasoning-patterns/train.py) |
| [Data Repetition in Long-CoT SFT](repeat-cot/) † | What if the student sees a strong example again immediately? | [`repeat-cot`](repeat-cot/train.py) |
| [Phi-4-reasoning](phi4-reasoning/) † | What changes when only the harder prompts carry long traces? | [`phi4-reasoning`](phi4-reasoning/train.py) |
| [Specializing Smaller Language Models](specialize-reasoners/) † | How much work can a teacher hint save? | [`specialize-reasoners`](specialize-reasoners/train.py) |
| [The CoT Collection](cot-collection/) † | Does including a rationale help the student transfer? | [`cot-collection`](cot-collection/train.py) |
| [CoTranslator](cotranslator/) † | Can you hide the answer from a student that learned from a reverse explanation? | [`cotranslator`](cotranslator/train.py) |
| [Draft-Thinking](draft-thinking/) † | Can a scratchpad be as terse as a shopping receipt? | [`draft-thinking`](draft-thinking/train.py) |
| [Connector-Aware Compact Reasoning](cac-cot/) † | What holds a compressed calculation together? | [`cac-cot`](cac-cot/train.py) |
| [TokenSkip](tokenskip/) † | Can the prompt request a compressed derivation? | [`tokenskip`](tokenskip/train.py) |
| [PersonaMath](personamath/) † | Can the same reasoning be taught through different roles? | [`personamath`](personamath/train.py) |
| [Stop Unnecessary Reflection](stop-reflecting/) † | When is checking the answer just repetition? | [`stop-reflecting`](stop-reflecting/train.py) |
| [Demystifying Long Chain-of-Thought](long-cot/) † | Can a model learn to revisit a bad step? | [`long-cot`](long-cot/train.py) |
| [Light-R1](light-r1/) † | Does the order of short and long examples matter? | [`light-r1`](light-r1/train.py) |
| [DeepSeek-V3](deepseek-v3/) † | How much reasoning should survive distillation? | [`deepseek-v3`](deepseek-v3/train.py) |
| [Qwen3](qwen3/) † | Can one model switch between a short answer and a worked solution? | [`qwen3`](qwen3/train.py) |
| [Orca-Math](orca-math/) † | What does a student do after its first answer fails? | [`orca-math`](orca-math/train.py) |
| [DeepSeekMath-V2](deepseekmath-v2/) † | Can a model check its own derivation? | [`deepseekmath-v2`](deepseekmath-v2/train.py) |
| [Critique Fine-Tuning](critique-finetuning/) † | Can a student learn more by grading a solution than by copying it? | [`critique-finetuning`](critique-finetuning/train.py) |
| [Learning From Mistakes](learning-from-mistakes/) † | Does a wrong calculation help a student see the right operation? | [`learning-from-mistakes`](learning-from-mistakes/train.py) |
| [InfinityMATH](infinitymath/) † | Can one worked example teach a whole family of calculations? | [`infinitymath`](infinitymath/train.py) |
| [MetaMath](metamath/) † | Can a question teach its own inverse? | [`metamath`](metamath/train.py) |
| [OpenMathInstruct-2](openmathinstruct-2/) † | What is the value of a second solution for the same problem? | [`openmathinstruct-2`](openmathinstruct-2/train.py) |
| [OpenMathInstruct-1](openmathinstruct/) † | Can an intermediate calculation carry more supervision than a final answer? | [`openmathinstruct`](openmathinstruct/train.py) |
| [MAmmoTH](mammoth/) † | When should a student see a program instead of a written solution? | [`mammoth`](mammoth/train.py) |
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
| [SearchInstruct](searchinstruct/) † | Can a small domain collection supply its own retrieval instructions? | [`searchinstruct`](searchinstruct/train.py) |
| [Distilling retrieval agents](agent-distillation/) † | Does giving the student a first thought help it choose a useful query? | [`agent-distillation`](agent-distillation/train.py) |
| [ReasonRank](reasonrank/) † | Can explaining relevance teach a ranker which passage to read? | [`reasonrank`](reasonrank/train.py) |
| [Agent-R](agent-r/) † | When a patch fails, should the agent explain what went wrong before trying again? | [`agent-r`](agent-r/train.py) |
| [Seal-Tools](seal-tools/) † | How does an agent learn the boundary between a question and a tool argument? | [`seal-tools`](seal-tools/train.py) |
| [Textbooks Are All You Need](phi-1/) † | What does a debugging exercise add to a clean solution? | [`phi-1`](phi-1/train.py) |
| [Cross-language code transfer](cross-language-code/) † | Can examples in another language help a Python model? | [`cross-language-code`](cross-language-code/train.py) |
| [InverseCoder](inversecoder/) † | How do you turn a solution into another useful prompt? | [`inversecoder`](inversecoder/train.py) |
| [OpenCodeInterpreter](opencodeinterpreter/) † | Does a failed assertion make the next edit easier? | [`opencodeinterpreter`](opencodeinterpreter/train.py) |
| [WaveCoder](wavecoder/) † | What can a model learn from a function besides how to write it? | [`wavecoder`](wavecoder/train.py) |
| [Magicoder](magicoder/) † | What if an exercise starts with an ordinary line of code? | [`magicoder`](magicoder/train.py) |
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
| [GLAN](glan/) † | Can a syllabus produce more varied questions than a single example? | [`glan`](glan/train.py) |
| [CodecLM](codeclm/) † | Can a short description of a task generate a useful new request? | [`codeclm`](codeclm/train.py) |
| [MAmmoTH2](mammoth-2/) † | How much cleanup does an extracted question need? | [`mammoth-2`](mammoth-2/train.py) |
| [Instruction backtranslation](instruction-backtranslation/) † | What question would make this paragraph a good answer? | [`instruction-backtranslation`](instruction-backtranslation/train.py) |
| [Baize](baize/) | Where does a good follow-up question come from? | [`baize`](baize/train.py) |
| [Constitutional AI](constitutional-ai/) | What happens between a draft and a revision? | [`constitutional-ai`](constitutional-ai/train.py) |
| [Dromedary](dromedary/) | Can a model learn a rule you leave out of the prompt? | [`dromedary`](dromedary/train.py) |
| [Self-Instruct](self-instruct/) | How far can a few seed instructions take you? | [`self-instruct`](self-instruct/train.py) |
| [Unnatural Instructions](unnatural-instructions/) | How many ways can you ask for the same thing? | [`unnatural-instructions`](unnatural-instructions/train.py) |
| [WizardCoder](wizardcoder/) † | Can a small coding exercise grow a second constraint? | [`wizardcoder`](wizardcoder/train.py) |
| [WizardLM](wizardlm/) | Can you make a dataset harder without changing its subject? | [`wizardlm`](wizardlm/train.py) |
| [WizardMath](wizardmath/) | Can the model write a harder version of its homework? | [`wizardmath`](wizardmath/train.py) |
