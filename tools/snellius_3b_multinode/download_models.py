"""Run before the GPU job, with authorized HF credentials configured."""
from huggingface_hub import snapshot_download

for repo, directory in [('meta-llama/Llama-3.2-3B-Instruct','models/Llama-3.2-3B-Instruct'),
                        ('facebook/contriever','models/contriever')]:
    snapshot_download(repo,local_dir=directory,
        allow_patterns=['*.json','*.safetensors','*.bin','*.txt','*.model'],
        ignore_patterns=['original/*','*.h5','*.msgpack','*.ot'])
    print('Downloaded:',directory)
