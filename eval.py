import os
import json
import argparse


def get_text_tensor(action_pool, action_text_dict):
    import torch

    text_list = []
    for action in action_pool:
        text_embedding = torch.tensor(action_text_dict[action])
        text_list.append(text_embedding)
    text_tensor = torch.cat([tensor for tensor in text_list], dim=0)
    return text_tensor

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate an OEPP MLP or Transformer checkpoint.')
    parser.add_argument('--config', default='attention_config.yaml', help='YAML from the training run')
    parser.add_argument('--checkpoint', help='Checkpoint file (default: <split>_<T>.pth beside the run config)')

    args = parser.parse_args()

    import torch
    import yaml

    from dataset.dataset import Seq_action, load_action_embeddings, load_action_pool
    from model.MLP import MLP
    from model.attention import TransformerEncoder


    with open(args.config,'r') as file:
        config = yaml.safe_load(file)


    split = config['split']
    if split not in (1, 2):
        parser.error('split must be 1 or 2')
    T = config['T']
    is_pad = config['is_pad']
    feat = config['feature']
    model_n = config['model']['model_n']

    output_dir = os.path.dirname(os.path.abspath(args.config))
    model_dir = args.checkpoint or os.path.join(output_dir, f'{split}_{T}.pth')
    if not os.path.isfile(model_dir):
        raise FileNotFoundError(f'Checkpoint not found: {model_dir}. Pass the training run config.')

    train_action_pool = load_action_pool('data', split, 'base')
    test_action_pool = load_action_pool('data', split, 'novel')
    print("train_action_pool_size: ", len(train_action_pool))
    print("test_action_pool_size: ", len(test_action_pool))

    feat_dim, actions_text_dict = load_action_embeddings('data', feat)
    train_text_tensor = get_text_tensor(train_action_pool, actions_text_dict).cuda()
    test_text_tensor = get_text_tensor(test_action_pool, actions_text_dict).cuda()
    print(train_text_tensor.shape)
    print(test_text_tensor.shape)
    test_novel_dataset = Seq_action(root='data/',split=split, feat=feat, T=T, is_pad=is_pad, is_total=0, is_val=1)
    test_base_dataset = Seq_action(root='data/',split=split, feat=feat, T=T, is_pad=is_pad, is_total=0, is_val=2)
    train_val_dataset = Seq_action(root='data/', split=split, feat=feat, T=T, is_pad=is_pad,
                                   is_total=0, is_val=3)

    print("test_base: ",len(test_base_dataset))
    print("test_novel: ",len(test_novel_dataset))
    print("validation: ", len(train_val_dataset))

    test_base_loader = torch.utils.data.DataLoader(dataset=test_base_dataset, batch_size=1, shuffle=False, drop_last=False)
    test_novel_loader = torch.utils.data.DataLoader(dataset=test_novel_dataset, batch_size=1, shuffle=False, drop_last=False)
    train_val_loader = torch.utils.data.DataLoader(dataset=train_val_dataset, batch_size=1, shuffle=False,
                                                    drop_last=False)


    if model_n == 'MLP':
        model = MLP(dim=feat_dim, T=T)
    elif model_n == 'attention':
        model = TransformerEncoder(input_dim=feat_dim, hidden_dim=feat_dim, num_layers=config['model']['num_layers'], num_heads=config['model']['num_heads'], T=T)

    model.load_state_dict(torch.load(model_dir, map_location='cpu', weights_only=True))
    model.cuda()
    print(model)
    print("-------test----------")
    model.eval()

    val_acc_num = 0
    val_total_num = 0
    val_task_match = 0
    val_miou = 0
    val_sr_num = 0
    val_output_json = []
    val_output_json_dir = os.path.join(output_dir,'val_output.json')

    for data in train_val_loader:
        list_pred = []
        list_true = []
        set_pred = set()
        set_true = set()
        correct_f = 0
        vid, _, _, frames, action_list, _, _, labels, _ = data
        # print(vid[0])

        frames = frames.cuda()
        labels = labels.cuda()
        if model_n == 'MLP':
            # action_tensors = action_tensors.cuda()
            frames_embedding_list = model(frames)  # [[B,512],[B,512]]

        elif model_n == 'attention':
            frames_embedding_list = model(frames)  # [[B,512],[B,512]]
        # print(len(frames_embedding_list))
        # end_embedding = end_model(end_frames)
        for i in range(T):
            frames_embedding = frames_embedding_list[i]
            label = labels[:, i]
            sim_logits = torch.nn.functional.cosine_similarity(frames_embedding.unsqueeze(1),
                                                               train_text_tensor.unsqueeze(0), dim=2)  # 256 666
            sim_logits = sim_logits / 0.1
            sim_logits_softmax = torch.nn.functional.softmax(sim_logits, dim=1)
            # print(sim_logits_softmax)
            # loss += cost(sim_logits_softmax, label)
            gt_indices = label
            pred_indices = torch.argmax(sim_logits_softmax, dim=1)
            # print(gt_indices)
            # print(pred_indices)
            set_pred.add(pred_indices[0].tolist())
            set_true.add(gt_indices[0].tolist())
            list_pred.append(train_action_pool[pred_indices[0].tolist()])
            list_true.append(train_action_pool[gt_indices[0].tolist()])
            # print(list_pred)
            # print(list_true)

            correct_predictions = torch.eq(pred_indices, gt_indices)
            num_correct = torch.sum(correct_predictions).item()
            if num_correct == 1:
                correct_f += 1
            val_acc_num += num_correct
            val_total_num += label.shape[0]
        if correct_f == T:
            val_sr_num += 1
        iou = 100.0 * len(set_pred.intersection(set_true)) / len(set_pred.union(set_true))
        val_miou += iou
        val_output_json.append({'vid':vid,'list_pred':list_pred,'list_true':list_true,'sr':correct_f == T,'acc':correct_f/T,'iou':iou})
        # total_loss += loss
    with open(val_output_json_dir, 'w') as f:
        json.dump(val_output_json, f)
    print("val_acc: ", val_acc_num / val_total_num)
    print("val_sr: ", val_sr_num / len(train_val_dataset))
    print("val_miou: ", val_miou / len(train_val_dataset))

    # with open(os.path.join(output_dir, 'output.txt'), 'a') as f:
    #     print("val_acc: ", val_acc_num / val_total_num,file=f)
    #     print("\n", file=f)
    #     print("val_sr: ", val_sr_num / len(train_val_dataset),file=f)
    #     print("\n", file=f)
    #     print("val_miou: ", val_miou / len(train_val_dataset),file=f)
    #     print("\n", file=f)

    base_acc_num = 0
    base_total_num = 0
    base_task_match = 0
    base_miou = 0
    base_sr_num = 0
    base_output_json = []
    base_output_json_dir = os.path.join(output_dir, 'base_output.json')

    for data in test_base_loader:
        list_pred = []
        list_true = []
        set_pred = set()
        set_true = set()
        correct_f = 0
        vid, _, _, frames, action_list, _, _, labels, _ = data

        frames = frames.cuda()
        labels = labels.cuda()
        if model_n == 'MLP':
            # action_tensors = action_tensors.cuda()
            frames_embedding_list = model(frames)  # [[B,512],[B,512]]

        elif model_n == 'attention':
            frames_embedding_list = model(frames)  # [[B,512],[B,512]]
        # print(len(frames_embedding_list))
        # end_embedding = end_model(end_frames)
        for i in range(T):
            frames_embedding = frames_embedding_list[i]
            label = labels[:, i]
            sim_logits = torch.nn.functional.cosine_similarity(frames_embedding.unsqueeze(1),
                                                               train_text_tensor.unsqueeze(0), dim=2)  # 256 666
            sim_logits = sim_logits / 0.1
            sim_logits_softmax = torch.nn.functional.softmax(sim_logits, dim=1)
            # print(sim_logits_softmax)
            # loss += cost(sim_logits_softmax, label)
            gt_indices = label
            pred_indices = torch.argmax(sim_logits_softmax, dim=1)
            set_pred.add(pred_indices[0].tolist())
            set_true.add(gt_indices[0].tolist())
            list_pred.append(train_action_pool[pred_indices[0].tolist()])
            list_true.append(train_action_pool[gt_indices[0].tolist()])

            correct_predictions = torch.eq(pred_indices, gt_indices)
            num_correct = torch.sum(correct_predictions).item()
            if num_correct == 1:
                correct_f += 1
            base_acc_num += num_correct
            base_total_num += label.shape[0]
        if correct_f == T:
            base_sr_num += 1
        iou = 100.0 * len(set_pred.intersection(set_true)) / len(set_pred.union(set_true))
        base_miou += iou
        base_output_json.append(
            {'vid': vid, 'list_pred': list_pred, 'list_true': list_true, 'sr': correct_f == T, 'acc': correct_f / T,
             'iou': iou})
    with open(base_output_json_dir, 'w') as f:
        json.dump(base_output_json, f)
    print("base_acc: ", base_acc_num / base_total_num)
    print("base_sr: ", base_sr_num / len(test_base_dataset))
    print("base_miou: ", base_miou / len(test_base_dataset))
    # with open(os.path.join(output_dir, 'output.txt'), 'a') as f:
    #     print("base_acc: ", base_acc_num / base_total_num,file=f)
    #     print("\n", file=f)
    #     print("base_sr: ", base_sr_num / len(test_base_dataset),file=f)
    #     print("\n", file=f)
    #     print("base_miou: ", base_miou / len(test_base_dataset),file=f)
    #     print("\n", file=f)

    novel_acc_num = 0
    novel_total_num = 0
    novel_task_match = 0
    novel_miou = 0
    novel_sr_num = 0
    novel_output_json = []
    novel_output_json_dir = os.path.join(output_dir, 'novel_output.json')

    for data in test_novel_loader:
        list_pred = []
        list_true = []
        set_pred = set()
        set_true = set()
        correct_f = 0
        vid, _, _, frames, action_list, _, _, labels, _ = data

        frames = frames.cuda()
        labels = labels.cuda()
        if model_n == 'MLP':
            # action_tensors = action_tensors.cuda()
            frames_embedding_list = model(frames)  # [[B,512],[B,512]]

        elif model_n == 'attention':
            frames_embedding_list = model(frames)  # [[B,512],[B,512]]
        # print(len(frames_embedding_list))
        # end_embedding = end_model(end_frames)
        loss = 0
        for i in range(T):
            frames_embedding = frames_embedding_list[i]
            label = labels[:, i]
            sim_logits = torch.nn.functional.cosine_similarity(frames_embedding.unsqueeze(1),
                                                               test_text_tensor.unsqueeze(0), dim=2)  # 256 666
            sim_logits = sim_logits / 0.1
            sim_logits_softmax = torch.nn.functional.softmax(sim_logits, dim=1)
            # print(sim_logits_softmax)
            gt_indices = label
            pred_indices = torch.argmax(sim_logits_softmax, dim=1)
            set_pred.add(pred_indices[0].tolist())
            set_true.add(gt_indices[0].tolist())
            list_pred.append(test_action_pool[pred_indices[0].tolist()])
            list_true.append(test_action_pool[gt_indices[0].tolist()])

            correct_predictions = torch.eq(pred_indices, gt_indices)
            num_correct = torch.sum(correct_predictions).item()
            if num_correct == 1:
                correct_f += 1
            novel_acc_num += num_correct
            novel_total_num += label.shape[0]
        if correct_f == T:
            novel_sr_num += 1
        iou = 100.0 * len(set_pred.intersection(set_true)) / len(set_pred.union(set_true))
        novel_miou += iou
        novel_output_json.append(
            {'vid': vid, 'list_pred': list_pred, 'list_true': list_true, 'sr': correct_f == T, 'acc': correct_f / T,
             'iou': iou})
    with open(novel_output_json_dir, 'w') as f:
        json.dump(novel_output_json, f)
    print("novel_acc: ", novel_acc_num / novel_total_num)
    print("novel_sr: ", novel_sr_num / len(test_novel_dataset))
    print("novel_miou: ", novel_miou / len(test_novel_dataset))
    # with open(os.path.join(output_dir, 'output.txt'), 'a') as f:
    #     print("novel_acc: ", novel_acc_num / novel_total_num,file=f)
    #     print("\n", file=f)
    #     print("novel_sr: ", novel_sr_num / len(test_novel_dataset),file=f)
    #     print("\n", file=f)
    #     print("novel_miou: ", novel_miou / len(test_novel_dataset),file=f)
    #     print("\n", file=f)









