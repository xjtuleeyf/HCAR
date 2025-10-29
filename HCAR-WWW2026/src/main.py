import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM
from swift import SwiftArguments
from hcar.trainer_ms_swift import HCARTrainer

def main(config_path):
    cfg = yaml.safe_load(open(config_path))
    model_name = cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    args = SwiftArguments(**cfg["swift_args"])
    trainer = HCARTrainer(model, tokenizer, args, anchor_data=None)
    trainer.train()

if __name__ == "__main__":
    import sys
    main(sys.argv[1])
