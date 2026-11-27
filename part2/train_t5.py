import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb
from load_data import DEFAULT_NUM_WORKERS, SQL_LESS_THAN_PLACEHOLDER, load_t5_data
from utils import compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0
MAX_SQL_TOKENS = 512

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")
    
    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=1e-1)
    parser.add_argument('--weight_decay', type=float, default=0)

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=0,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=0,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=0,
                        help="Stop after this many epochs without improved dev loss (0 disables early stopping)")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=DEFAULT_NUM_WORKERS,
                        help="Number of DataLoader workers per split")

    args = parser.parse_args()
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    best_loss = float('inf')
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        eval_loss, _ = eval_epoch(model, dev_loader, generate=False)
        print(f"Epoch {epoch}: Dev loss: {eval_loss}")

        if args.use_wandb:
            wandb.log({'train/loss': tr_loss, 'dev/loss': eval_loss}, step=epoch)

        if eval_loss < best_loss:
            best_loss = eval_loss
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False)
        if epochs_since_improvement == 0:
            save_model(checkpoint_dir, model, best=True)

        if args.patience_epochs > 0 and epochs_since_improvement >= args.patience_epochs:
            break

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()
    optimizer.zero_grad(set_to_none=True)

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
            use_cache=False,
        )['logits']

        non_pad = decoder_targets != PAD_IDX
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None: 
            scheduler.step()

        with torch.no_grad():
            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
        del logits, loss

    return total_loss / total_tokens




def generate_sql_batch(model, tokenizer, encoder_input, encoder_mask, starter_ids):
    generated_ids = model.generate(
        input_ids=encoder_input,
        attention_mask=encoder_mask,
        decoder_input_ids=starter_ids.to(DEVICE),
        decoder_start_token_id=starter_ids[0, 0].item(),
        max_new_tokens=MAX_SQL_TOKENS,
        num_beams=1,
        do_sample=False,
    )
    queries = tokenizer.batch_decode(
        generated_ids.cpu(), skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return [query.replace(SQL_LESS_THAN_PLACEHOLDER, "<") for query in queries]





@torch.inference_mode()
def eval_epoch(model, dev_loader, *, generate):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction='sum')
    total_loss = 0.0
    total_tokens = 0
    queries = []

    description = "Dev generation + loss" if generate else "Dev loss"
    dev_batches = tqdm(dev_loader, desc=description, unit="batch")
    for encoder_input, encoder_mask, decoder_input, decoder_targets, starter_ids in dev_batches:
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input.to(DEVICE),
            use_cache=False,
        ).logits

        total_loss += criterion(logits.flatten(0, 1), decoder_targets.flatten()).item()
        total_tokens += (decoder_targets != PAD_IDX).sum().item()
        del logits

        if generate:
            queries.extend(generate_sql_batch(
                model, dev_loader.dataset.tokenizer, encoder_input, encoder_mask, starter_ids
            ))

    return total_loss / total_tokens, queries



@torch.inference_mode()
def test_inference(model, test_loader, model_sql_path, model_record_path):
    model.eval()
    queries = []
    for encoder_input, encoder_mask, starter_ids in tqdm(test_loader, desc="Test generation", unit="batch"):
        queries.extend(generate_sql_batch(
            model, test_loader.dataset.tokenizer, encoder_input.to(DEVICE),
            encoder_mask.to(DEVICE), starter_ids
        ))

    errors = save_queries_and_records(queries, model_sql_path, model_record_path)
    return sum(bool(error) for error in errors) / len(queries)



def main():
    # Get key arguments
    args = get_args()
    if args.use_wandb:
        # Recommended: Using wandb (or tensorboard) for result logging can make experimentation easier
        setup_wandb(args)

    # Load the data and the model
    train_loader, dev_loader, test_loader = load_t5_data(
        args.batch_size, args.test_batch_size, num_workers=args.num_workers
    )
    model = initialize_model(args)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader))

    # Train 
    train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate
    del scheduler, optimizer, model
    model = load_model_from_checkpoint(args, best=True)
    model.eval()
    
    # Dev set
    experiment_name = args.experiment_name
    model_type = 'ft' if args.finetune else 'scr'
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_dev.pkl')
    dev_loss, dev_queries = eval_epoch(model, dev_loader, generate=True)
    save_queries_and_records(dev_queries, model_sql_path, model_record_path)
    dev_sql_em, dev_record_em, dev_record_f1, dev_errors = compute_metrics(
        gt_sql_path, model_sql_path, gt_record_path, model_record_path
    )
    dev_error_rate = sum(bool(error) for error in dev_errors) / len(dev_errors)
    print(f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}")
    print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    # Test set
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_test.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_test.pkl')
    test_error_rate = test_inference(model, test_loader, model_sql_path, model_record_path)
    print(f"Test set results: {test_error_rate*100:.2f}% of the generated outputs led to SQL errors")

if __name__ == "__main__":
    main()
