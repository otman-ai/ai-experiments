# Transformers

This is an implementation of transformers from scratch. We perfoms some hyperparamters experiments and report the results in `expN` where `N` is the experiment number.

## Experiments

- `exp1`: The first experiment we run, we created 5 different transformer architecture, trained them on same dataset. The goal is to understind how the architecture is related to model generalization. Find all the ouputs inside [`exp1/`](exp1/)

```bash
modal run --detach .\train_modal.py::exp1 --epochs 10
```

- `exp2` : We scaled the dataset from 1M Tokens to 80M tokens, the new dataset contains english poems of different authors, from William Shakespeare, Edmund Spenser, Thomas Hardy and so on. You can download the dataset at [english_poems](https://huggingface.co/datasets/otmanheddouch/english-peoms). We found that just by increase the training samples, the model start generalizing better even with small architecture. Find more at [`exp2/`](exp2/).

```bash
modal run --detach .\train_modal.py::exp2 --epochs 10
```

- `exp3`: We want to know the effect of `RoPe` in transformers, that is why we trained two similar tranformer architecture one with simple position embeddings,the other with `RoPe`. [`exp3/`](exp3/)

```bash
modal run --detach .\train_modal.py::exp3 --epochs 10
```


- `exp4`: The difference between MultiHead Attention, Multi Query Attention and Grouped Query Attention. [`exp4/`](exp4/)

```bash
modal run --detach .\train_modal.py::exp4 --epochs 10
```