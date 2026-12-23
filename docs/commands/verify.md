# verify

```bash
weightwright verify DIR                    # do the files match the record?
weightwright verify DIR BASE FINE_TUNE     # and are the weights what the record says?
```

The first form checks the SHA-256 of every file that [`apply`](apply.md) wrote.

The second form also recomputes every tensor from the two parents. It confirms that each one has exactly the value the rule
gives, and that the model differs from the base in the recorded tensors and nowhere else:

```text
repaired: OK, 8 files checked against the record
38 tensors recomputed from both parents, 32 differ from the base
```

The exit code is 0 if everything matches and 1 if not, with a list of the differences. Files that `apply` did not write, such as
your own notes, are ignored; extra weight files are reported.
