To run manually:

```shell
bazel run //maldoca/js/ir:jsir_gen -- \
  --input_file $(pwd)/maldoca/js/ir/transforms/constant_propagation/tests/oversized_values/input.js \
  --passes "source2ast,ast2jsir,constprop,jsir2ast,ast2source"
```
