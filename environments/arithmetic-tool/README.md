# Arithmetic tool

Send a small integer expression to a calculator, read the result, then give a final answer. The parser accepts two operands and one operator.

The standalone Harbor package includes a generated sample in tasks.jsonl. In paper forks edit datasets/arithmetic-tool/train.jsonl. Each record includes prompt, answer, expression. Keep evaluation data separate.

```sh
grad envs pull grad/arithmetic-tool
```
