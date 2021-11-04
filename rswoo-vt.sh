#!/bin/sh

#SBATCH -J  rswoo-vt   	 # Job name
#SBATCH -o  rswoo-vt.%j.out    # Name of stdout output file (%j expands to %jobId)
#SBATCH -t  72:00:00 		 # Run time (hh:mm:ss) - 1.5 hours

#### Select  GPU       
#SBATCH -p  2080ti     	 # queue  name  or  partiton name  2080ti ,2080ti 

#SBATCH   --gres=gpu:2         

##node  지정하지 않고 던지기 
#SBATCH   --nodes=1 
#SBATCH   --tasks-per-node=1
#SBATCH   --cpus-per-task=2 

SLURM_SUBMIT_DIR="$HOME/vtrainer/slurm_log/"

cd  $SLURM_SUBMIT_DIR

echo "SLURM_SUBMIT_DIR=$SLURM_SUBMIT_DIR"
echo "CUDA_HOME=$CUDA_HOME"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "CUDA_VERSION=$CUDA_VERSION"

module purge
module load autotools prun/1.3 gnu7/7.3.0 mpich/3.2.1  cuDNN/cuda/10.2/8.1.0.77 singularity cuda/10.2 nccl/cuda/10.2/2.8.3

echo "Start"
echo "conda PATH "

echo "source $HOME/anaconda3/etc/profile.d/conda.sh"
source  $HOME/anaconda3/etc/profile.d/conda.sh

echo "conda activate vtrainer"
conda activate vtrainer

python3  $HOME/vtrainer/train.py crunch

conda deactivate vtrainer

squeue  --job  $SLURM_JOBID 

echo  "##### END #####" 
