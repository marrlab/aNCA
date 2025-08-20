#!/bin/bash
######SBATCH --mem=150G
######SBATCH --nodelist=cpusrv50
######SBATCH --nodes=1
######SBATCH --cpus-per-task=1 
######SBATCH --ntasks=1  
######SBATCH --exclusive        

#SBATCH --gres=gpu:1
#SBATCH --partition=gpu_p
######SBATCH --qos=gpu_priority
######SBATCH -t 00:30:00 
#SBATCH --qos=gpu_normal
#SBATCH -t 1-00:00:00 
######SBATCH --qos=gpu_long
######SBATCH -t 3-00:00:00 
######SBATCH --partition=cpu_p
######SBATCH --qos=cpu_normal
######SBATCH -t 1-00:00:00 

######SBATCH --constraint="[a100_40gb]"
#v100_32gb|a100_40gb|a100_80gb|h100_80gb
#sinfo -N -p gpu_p -o "%N %G %t"

#SBATCH --nice=0
#SBATCH -o results/%x/output_%j.txt
#SBATCH -e results/%x/error_%j.txt

#SBATCH -J 16efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1

hostname
which python3
nvidia-smi

echo "python3 src/train.py --output 16efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1 --train_set AML --predict efficientnet_b0 --criterion Focal --input_channels 3 --resizeW 64 --resizeH 64 --fold 1 --learning_rate 0.0004 --att_percent 0.1"
python3 src/train.py --output 16efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1 --train_set AML --predict efficientnet_b0 --criterion Focal --input_channels 3 --resizeW 64 --resizeH 64 --fold 1 --learning_rate 0.0004 --att_percent 0.1
# echo "python3 src/eval.py --output efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1 --train_set AML --predict efficientnet_b0 --criterion Focal --input_channels 3 --resizeW 64 --resizeH 64 --fold 1 --learning_rate 0.0004 --att_percent 0.1 --batch_size 1 --model_path results/efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1/Final.pt"
# python3 src/eval.py --output efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1 --train_set AML --predict efficientnet_b0 --criterion Focal --input_channels 3 --resizeW 64 --resizeH 64 --fold 1 --learning_rate 0.0004 --att_percent 0.1 --batch_size 1 --model_path results/efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1/Final.pt

#########hNCA################
#########SBATCH -J e50w14d1_128_128_32_16efficientnet_b0_Focal_3_64_64_AML_0.0004_0.1+1
# echo "python3 src/train.py --output e50w14d1_128_128_32_16efficientnet_b0_Focal_@r@_AML+1 --train_set AML --predict efficientnet_b0 --criterion Focal --resizeW 64 --resizeH 64 --fold 1 --learning_rate 2e-4 --n_epochs 50 --dropout 0.1 --weight_decay 1e-4 --channel_n_1 128 --channel_n_2 128 --steps_1 32 --steps_2 16"
# python3 src/train.py --output e50w14d1_128_128_32_16efficientnet_b0_Focal_@r@_AML+1 --train_set AML --predict efficientnet_b0 --criterion Focal --resizeW 64 --resizeH 64 --fold 1 --learning_rate 2e-4 --n_epochs 50 --dropout 0.1 --weight_decay 1e-4 --channel_n_1 128 --channel_n_2 128 --steps_1 32 --steps_2 16

# sacct --units=G --format=JobID,JobName,MaxRSS,MaxVMSize -j $SLURM_JOB_ID