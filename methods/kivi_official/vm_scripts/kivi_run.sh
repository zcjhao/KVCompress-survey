while ! grep -q ALL_DONE run_all.log; do sleep 15; done
while ! grep -q -e KIVI_SETUP_DONE -e 'Error' kivi_setup.log; do sleep 15; done
grep -q KIVI_SETUP_DONE kivi_setup.log || { echo SETUP_FAILED; exit 1; }
mkdir -p kivi_out
for M in fp16 kivi4 kivi2; do
  echo "=== $M start $(date -u +%FT%TZ)"
  ~/miniforge3/envs/kivi/bin/python kivi_bench.py --mode $M --out kivi_out/$M.jsonl > kivi_out/$M.log 2>&1
  echo "=== $M exit=$? end $(date -u +%FT%TZ)"
done
echo KIVI_ALL_DONE
