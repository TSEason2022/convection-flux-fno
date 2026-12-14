#!/bin/bash -l
# Submit through submit_factorial.py only; its structured options set allocation time,
# prior allocation IDs, dependency, output paths, and immutable submission token.
#SBATCH --job-name=rb-factorial-smoke
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:A30:1
#SBATCH --mem=64G
#SBATCH --tmp=128G
#SBATCH --constraint=fastscratch
#SBATCH --time=00:01:00
#SBATCH --no-requeue
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${RBFACTORIAL_SUBMISSION_TOKEN:?Use submit_factorial.py; direct sbatch is prohibited}"
: "${GPU_JOB_BUDGET_SECONDS:?Missing reconciled allocation budget}"
study_output="${1:?Missing results directory}"
native_metadata="${2:?Missing durable native metadata directory}"
coarse_manifest="${3:?Missing coarse manifest}"
shift 3
module load pytorch/2.3.0
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=1
.venv-hpc3/bin/python factorial_study/submit_factorial.py --verify-launch --output "$study_output" --project "$PWD"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv-hpc3/bin/python -u factorial_study/stage_native.py --coarse-manifest "$coarse_manifest" --metadata-root "$native_metadata" --receipt-root "$study_output/staging" --budget-output "$study_output" --timeout-seconds 900 --smoke-only --smoke-cache "$PWD/data_native_smoke_cache"
exec .venv-hpc3/bin/python -u factorial_study/smoke_suite.py "$@" --native-manifest "${TMPDIR:?}/data_native/manifest.json"
