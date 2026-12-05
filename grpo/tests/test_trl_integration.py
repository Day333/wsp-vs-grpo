"""A tiny random CPU model checks training plumbing, not model quality."""
import gc
import tempfile
import unittest
from pathlib import Path


class TRLIntegrationTests(unittest.TestCase):
    def test_real_grpo_step_checkpoint_and_adapter_reload(self):
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, set_seed
        from trl import GRPOConfig, GRPOTrainer
        from grpo.evaluate import greedy_evaluate, load_eval_model
        from grpo.callbacks import MetricsCallback, ValidationCallback
        from grpo.monitor import RewardMonitor

        torch.set_num_threads(1)
        set_seed(42)
        backend = Tokenizer(WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
                                       **{f"token{i}": i for i in range(4, 32)}}, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                            bos_token="<bos>", eos_token="<eos>", unk_token="<unk>", padding_side="left")
        tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{% if add_generation_prompt %}token4 {% endif %}"
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
            eos_token_id=2, pad_token_id=0, bos_token_id=1,
        ))
        rows = [{"prompt": [{"role": "user", "content": "token5 token6"}], "answer": "2", "example_id": i} for i in range(2)]
        # Local temporary storage avoids NFS unlink semantics for memory-mapped weights.
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            path = Path(directory)
            base_path = path / "base"
            model.save_pretrained(base_path)
            tokenizer.save_pretrained(base_path)
            model.config._name_or_path = str(base_path)
            # Deliberately controlled rewards guarantee an advantage signal in this plumbing test.
            def contrasting_rewards(completions, **kwargs):
                return [float(index % 2) for index in range(len(completions))]
            args = GRPOConfig(
                output_dir=str(path / "run"), use_cpu=True, bf16=False, fp16=False,
                max_steps=1, per_device_train_batch_size=1, gradient_accumulation_steps=2,
                num_generations=2, max_completion_length=8, temperature=1.0,
                top_p=1.0, top_k=0, beta=0.02, scale_rewards="none", loss_type="dr_grpo",
                mask_truncated_completions=False, learning_rate=0.01,
                report_to="none", save_steps=1, logging_steps=1, disable_tqdm=True,
                dataloader_pin_memory=False, use_vllm=False, seed=42,
            )
            output = path / "run"
            output.mkdir()
            config = {"task": "gsm8k", "rewards": {"correctness_weight": 2.0, "format_weight": 0.1},
                      "training": {"num_generations": 2}, "audit": {"every_batches": 1, "max_samples": 2},
                      "evaluation": {"every_steps": 1, "batch_size": 2, "max_new_tokens": 8}}
            monitor = RewardMonitor(config, tokenizer, output, {0, 2})
            validation = ValidationCallback(config, tokenizer, rows, output, {"requested": False})
            trainer = GRPOTrainer(model=model, args=args, processing_class=tokenizer,
                                  train_dataset=Dataset.from_list(rows), reward_funcs=[monitor, contrasting_rewards],
                                  peft_config=LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                                                        lora_dropout=0.0, task_type="CAUSAL_LM"),
                                  callbacks=[MetricsCallback(output), validation])
            validation.trainer = trainer
            frozen = {name: parameter.detach().clone() for name, parameter in trainer.model.named_parameters() if not parameter.requires_grad}
            trainable = {name: parameter.detach().clone() for name, parameter in trainer.model.named_parameters() if parameter.requires_grad}
            trainer.train()
            self.assertEqual(trainer.state.global_step, 1)
            self.assertTrue((path / "run/checkpoint-1/trainer_state.json").exists())
            self.assertTrue((path / "run/best/selection.json").exists())
            self.assertTrue((path / "run/rollout_metrics.jsonl").exists())
            self.assertTrue(any(not torch.equal(trainable[name], parameter) for name, parameter in trainer.model.named_parameters() if parameter.requires_grad))
            self.assertTrue(all(torch.equal(frozen[name], parameter) for name, parameter in trainer.model.named_parameters() if not parameter.requires_grad))
            best = path / "export"
            trainer.save_model(str(best))
            reloaded = load_eval_model(str(best), str(base_path), torch.float32)
            trainer.model.train()
            rng_before = torch.random.get_rng_state().clone()
            metrics = greedy_evaluate(trainer.model, tokenizer, rows, batch_size=2, max_new_tokens=8)
            self.assertTrue(trainer.model.training)
            self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
            self.assertEqual(metrics["n"], 2)
            inputs = tokenizer("token5 token6", return_tensors="pt")
            trainer.model.eval()
            reloaded.eval()
            with torch.inference_mode():
                original_logits = trainer.model(**inputs).logits
                loaded_logits = reloaded(**inputs).logits
            torch.testing.assert_close(original_logits, loaded_logits)
            validation.trainer = None
            del trainer, reloaded, model, original_logits, loaded_logits
            gc.collect()


if __name__ == "__main__":
    unittest.main()
