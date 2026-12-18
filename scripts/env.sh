# Settings shared by the run scripts; sourced, not run. Every value can be overridden from the environment.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export PYTORCH_ENABLE_MPS_FALLBACK=1 TOKENIZERS_PARALLELISM=false
PY=${PYTHON:-python}        # the main environment: VisionReasoner, MedReasoner, MedGemma and every analysis
                            # (scripts given the model "lens" re-execute themselves under $LENS_PYTHON)
MODELS="medgemma lens vr medreasoner"
mkdir -p logs

# step <tag> <command...>: runs one step, writes its output to logs/<tag>.log and stops the script on a failure.
# The experiment scripts skip records they have already written, so a stopped script can simply be started again.
step() {
  local tag=$1; shift
  echo "[$(date '+%H:%M:%S')] $tag"
  "$@" > "logs/$tag.log" 2>&1 || { echo "FAILED $tag (see logs/$tag.log)"; exit 1; }
  tail -n 1 "logs/$tag.log"
}
