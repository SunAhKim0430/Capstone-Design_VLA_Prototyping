# Stage A: HOT3D 사람 데이터로 학습 (LAPA-7B-openx에서 시작)

EXP=${EXP:-stageA_test}; DATA=${DATA:-hot3d_O.jsonl}; STEPS=${STEPS:-500}; N_ACT=${N_ACT:-6}; N_GPU=${N_GPU:-2}
export SCRIPT_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
export PROJECT_DIR="$( cd -- "$( dirname -- "$SCRIPT_DIR" )" &> /dev/null && pwd )"
cd $PROJECT_DIR
export PYTHONPATH="$PYTHONPATH:$PROJECT_DIR"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-.95}

export absolute_path=$PROJECT_DIR
export llama_tokenizer_path="$absolute_path/lapa_checkpoints/tokenizer.model"
export output_dir="$absolute_path/outputs"
export project_id='lapa'
export experiment_note='lapa_finetune'
export dataset_path="$absolute_path/data/$DATA"
export experiment_id="$EXP"
echo "[Stage A] EXP=$EXP DATA=$DATA STEPS=$STEPS N_ACT=$N_ACT N_GPU=$N_GPU"
test -f "$dataset_path" || { echo "학습 파일 없음: $dataset_path"; exit 1; }

python3 -u -m latent_pretraining.train \
    --seed=${SEED:-42} \
    --modality='vision,action,delta' \
    --mesh_dim="!-1,$N_GPU,1,1" \
    --dtype='bf16' \
    --total_steps=$STEPS \
    --log_freq=1 \
    --eval_steps=0 \
    --save_model_freq=0 \
    --eval_log_freq=100 \
    --save_milestone_freq=$STEPS \
    --load_llama_config='7b' \
    --load_checkpoint="params::$absolute_path/lapa_checkpoints/params" \
    --update_llama_config="dict(action_vocab_size=245,delta_vocab_size=8,theta=50000000,max_sequence_length=2048,use_flash_attention=True,scan_attention=True,scan_query_chunk_size=512,scan_key_chunk_size=1024,remat_attention='nothing_saveable',scan_mlp=True,scan_mlp_chunk_size=8192,remat_mlp='nothing_saveable',remat_block='nothing_saveable',scan_layers=True)" \
    --tokenizer.vocab_file="$llama_tokenizer_path" \
    --optimizer.type='adamw' \
    --llama.action_vocab_size=245 \
    --llama.delta_vocab_size=8 \
    --optimizer.accumulate_gradient_steps=1 \
    --optimizer.adamw_optimizer.weight_decay=0 \
    --optimizer.adamw_optimizer.lr=2e-5 \
    --optimizer.adamw_optimizer.end_lr=2e-5 \
    --optimizer.adamw_optimizer.lr_warmup_steps=0 \
    --optimizer.adamw_optimizer.lr_decay_steps=100 \
    --use_data_sharded_loader=True \
    --train_dataset.type='json_vision_delta_action' \
    --train_dataset.delta_vision_action_processor.fields_from_example='fields' \
    --train_dataset.delta_vision_action_processor.n_tokens_per_action=$N_ACT \
    --train_dataset.delta_vision_action_processor.n_tokens_per_delta=4 \
    --train_dataset.delta_vision_action_processor.img_aug=True \
    --train_dataset.delta_vision_action_processor.vqgan_checkpoint_path="$absolute_path/lapa_checkpoints/vqgan" \
    --train_dataset.delta_vision_action_processor.image_absolute_path="$absolute_path/data/" \
    --train_dataset.delta_vision_action_processor.max_n_frames=1 \
    --train_dataset.json_delta_action_dataset.mode="pad" \
    --train_dataset.json_delta_action_dataset.path="$dataset_path" \
    --train_dataset.json_delta_action_dataset.seq_length=384 \
    --train_dataset.json_delta_action_dataset.batch_size=128 \
    --train_dataset.json_delta_action_dataset.tokenizer_processes=1 \
    --train_dataset.json_delta_action_dataset.tokenizer_parallel_chunk_size=128 \
    --train_dataset.json_delta_action_dataset.tokenizer_parallel_batch_size=128 \
    --train_dataset.json_delta_action_dataset.use_data_sharded_loader=True \
    --checkpointer.save_optimizer_state=False \
    --autoresume=False \
    --logger.append_uuid=False \
    --logger.online=False \
    --logger.project_id="$project_id" \
    --logger.experiment_id="$experiment_id" \
    --logger.experiment_note="$experiment_note" \
    --logger.output_dir="$output_dir" \
    --logger.wandb_dir="$HOME/experiment_output/$project_id"