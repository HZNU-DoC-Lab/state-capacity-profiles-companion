"""Author implementation of the original architecture protocol."""
from state_profiles.protocol import ANALYSIS_ID, BASE_FEATURES, BASE_STATE, CONFOUNDS, EVAL_BATCHES, EVAL_BATCH_SIZE, HIDDEN_SIZES, INPUT_DIM, LR, MODEL_FAMILIES, N_PERMUTATIONS, RNG_SEED, SCRIPT_NAME, SEEDS, SEQ_LEN, STATE_CONFIGS, StateConfig, TASKS, TRAIN_BATCHES, TRAIN_BATCH_SIZE, TRAIN_EPOCHS, validate_protocol
from state_profiles.tasks.battery import task_batch, mixed_batch
from state_profiles.models.recurrent import ArtificialRNN, masked_bce
from state_profiles.interventions.output import apply_lapse
from state_profiles.training.original import train_agent
from state_profiles.fingerprints.activity import slope, dynamics_features, evaluate
from state_profiles.analysis.identification import residualize, X_frame, clf_pipe, reg_pipe, match_pairs, grouped_score, run_gates, leave_one_arch, hybrid_recovery
