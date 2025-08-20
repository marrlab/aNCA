#!/bin/bash
#SBATCH --output=results/%x/output_%j.txt  
#SBATCH --error=results/%x/error_%j.txt   
#SBATCH --mem=160G
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu_p
#####SBATCH --nodelist=gpusrv[53-55,57-63,66-68,71-77],supergpu[09,14,15]
#SBATCH --qos=gpu_normal
#SBATCH -c 1
#SBATCH -t 2-00:00:00 
#SBATCH --nice=0

######## Usage ########
######## sbatch --job-name=pool1_mll train.sbatch pool1_mll ########

denoises=(False)
predicts=("pool1")
train_sets=("MLL")
folds=(1 2 3 4 5)
resizes=(64)
criterions=("CE")

job_name="$1"
hostname
which python3
nvidia-smi

for train_set in "${train_sets[@]}"; do
  for denoise in "${denoises[@]}"; do
    for predict in "${predicts[@]}"; do
      for fold in "${folds[@]}"; do
        for resize in "${resizes[@]}"; do
          for criterion in "${criterions[@]}"; do
            output="${job_name}"
            echo "python3 train.py --output $output --denoise $denoise --criterion $criterion --predict $predict --resize $resize --fold $fold --train_set $train_set"
            
            python3 train.py --output "$output" --denoise "$denoise" --criterion "$criterion" --predict $predict --resize $resize --fold "$fold" --train_set "$train_set"
          done
        done
      done
    done
  done
done