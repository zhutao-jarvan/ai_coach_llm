"""CPU / PyTorch Eager。先预测，再用 --section 1 到 7 单独观察。"""
import argparse
import math

import torch


def show(name, x, values=False, memory=False):
    # stride 中文通常翻译为步长（跨距），单位是元素个数，而非字节数。
    # x.stride() 返回一个 tuple，每个维度对应一个步长。
    # 对于当前二维 Tensor，stride = (4, 1)：
    #   - x.stride(0): 行索引增加 1，指针移动 4 个元素。
    #   - x.stride(1): 列索引增加 1，指针移动 1 个元素。
    print(f'{name}: shape={tuple(x.shape)} stride={x.stride()} dtype={x.dtype} '
          f'device={x.device} is_contiguous={x.is_contiguous()}')
    if memory:
        # x.storage_offset(): x 第一个元素的元素偏移量
        # x.numel(): x 成员数量
        # base(x)：底层存储空间的起始地址（基地址）
        # x.data_ptr()：当前 Tensor 第一个逻辑元素的内存地址
        print(f'  ndim={x.ndim} numel={x.numel()} element_size={x.element_size()} B '
              f'storage_offset={x.storage_offset()} storage={base(x):#x} data_ptr={x.data_ptr():#x}')
    if values:
        print(x)


def base(x):
    return x.untyped_storage().data_ptr()


def layout():
    # torch.arange() 创建一个一维的 tensor
    #   默认情况下 start: 0，step: 1
    # .view(3, 4) -> 转换成 3 行 4 列的视图
    x = torch.arange(12, dtype=torch.int32).view(3, 4)
    # 取 x 的一个二维窗口 ([1, 1:3]):
    #   line range: [1-2], 代码中表示第一行到最后一行
    #   col  range: [1-3]，代码中表示第 1-3 列
    window = x[1:, 1:3]
    show('x', x, True, True)
    show('window', window, True, True)
    row, col = 1, 0
    offset = window.storage_offset() + row * window.stride(0) + col * window.stride(1)
    address = base(window) + offset * window.element_size()
    print(f'window[{row},{col}] 存储下标={offset} 地址={address:#x}')
    assert address == window[row, col].data_ptr()
    assert base(window) == base(x) and window.data_ptr() != x.data_ptr()
    assert window[row, col].item() == offset  # 仅因为底层是从 0 开始的 arange
    # 练习 1：换一个坐标，先手算再验证。

# torch.Tensor.view() 函数说明
# 假设 tensor x 有 12 个元素，且内存布局连续：
# x.view(12)          # 视图变为一维 Tensor
# x.view(3, 4)        # 视图变为二维 Tensor
# x.view(2, 2, 3)     # 视图变为三维 Tensor
# x.view(1, 2, 2, 3)  # 视图变为四维 Tensor
# 注意：参数 -1 表示 维度的大小由 PyTorch 根据元素总数和其他已知维度自动推算。
#      x.view(-1)       -> x.view(12)
#      x.view(3, -1)    -> x.view(3, 4)
#      x.view(2, -1, 3) -> x.view(2, 2, 3)
def dimensions():
    x = torch.arange(6).view(2, 3)
    # 交换 tensor 中的 dim0 和 dim1 两个维度；矩阵中 (0,1) (1,0) 的含义一样
    t = x.transpose(0, 1)
    for name, tensor in [('x', x), ('转置', t), ('底层顺序', x.view(-1))]:
        show(name, tensor, True, True)
    
    try:
        # 因为 t 转换成 1 维 tensor 后，无法找到固定的 stride ，因此会失败
        # 可以使用 t.reshape(-1) 和 t.contiguous().view(-1) 来解决，因为 t.view() 不允许复制
        t.view(-1)
    except RuntimeError as error:
        print('预期的 view 失败:', error)
    else:
        raise AssertionError('该布局不能用固定步长展平')
    # t.contiguous() 会复制原来的数据，但是 shape 不变
    packed = t.contiguous()
    # t.reshape(-1) 会在必要时复制数据，shape 一般都会变化
    flat = t.reshape(-1)
    alias = x.reshape(-1)
    show('连续化', packed, True, True)
    show('转置后 reshape', flat, True, True)
    show('原矩阵 reshape', alias, True, True)
    assert base(alias) == base(t) == base(x) == base(x.contiguous())
    assert base(packed) != base(x) and base(flat) != base(x)
    # torch.testing.assert_close() 是用来判断两个矩阵是否 接近、近似相等(默认不检查 stride)：
    # 检查两个 Tensor 的 shape、dtype、device、layout，以及对应位置的元素值是否足够接近（整数要求相等）。
    torch.testing.assert_close(packed.view(-1), flat)

    # x[0, 0] = 99 --> 设置第零行，零列的值为 99 
    # t[0, 0].item() 返回类型为 Number , item() 将只有一个元素的 Tensor 转换为 Python 标量
    x[0, 0] = 99
    print('写 x[0,0] 后，转置/共享 reshape/连续化/复制 reshape 首元素:',
          t[0, 0].item(), alias[0].item(), packed[0, 0].item(), flat[0].item())
    assert t[0, 0] == alias[0] == 99 and packed[0, 0] == flat[0] == 0

    batch, seq, heads, width = 1, 3, 2, 2
    # projection: 模拟 Attention 中 Query 投影后的结果
    projection = torch.arange(12).view(batch, seq, heads * width)
    # 将 embeding 后拆分多头
    # 假设 split 当前维度编号 [B, S, H, D] <==>  [0, 1, 2, 3] 
    split = projection.view(batch, seq, heads, width)
    # 矩阵转置形状：[B, H, S, D] <==> [0, 2, 1, 3]
    q = split.transpose(1, 2)
    # transpose()：指定哪两个维度交换位置。
    # permute()：指定所有维度重新排列之后的顺序。
    #   permuted 矩阵对应原始 split 编号维度 -> [0, 2, 1, 3] <==> [B, H, S, D]
    #   实际是 seq 和 heads 这两个维度 做转置（交换）
    permuted = split.permute(0, 2, 1, 3)
    assert base(permuted) == base(q) == base(projection)
    # q 和 permuted 是一样的
    torch.testing.assert_close(q, permuted)

    # 模拟内核返回紧凑的 [B,H,S,D]，避免只是把同一视图转回去。
    result = q.contiguous()
    # 矩阵转置形状：[B, S, H, D] <==> [0, 1, 2, 3] 
    restored = result.transpose(1, 2)
    # 矩阵回到和 projection 一样的形状了
    merged = restored.contiguous().view(batch, seq, heads * width)
    for name, tensor in [('投影', projection), ('拆头', split), ('Q', q),
                         ('换回 S,H', restored), ('合头', merged)]:
        show(name, tensor, True)
    torch.testing.assert_close(merged, projection)

    # 练习 2：对 result 直接 reshape 成 projection.shape，对比逐元素顺序。
    projection2 = result.transpose(1, 2).reshape(batch, seq, heads * width)
    show("projection2", projection2, True)
    torch.testing.assert_close(projection, projection2)

# 整数索引（Integer Indexing）与切片（Slicing）对维度数量的不同影响
# python 语法规则：
# | 语法            | 含义                         | 对维度的影响           |
# |-----------------|------------------------------|------------------------|
# | 整数索引         | 选中一个位置，负索引从末尾数 | 去掉该维度             |
# | start:stop:step | 按步长切片，含起点、不含终点 | 保留该维度，长度按切片计算 |
# | :               | 选中整个维度                 | 保留该维度，长度不变   |
# | ...             | 自动补齐所需的 :             | 保留对应维度，长度不变 |
def indexing():
    # tabel shape -> (5, 3)
    table = torch.arange(15).view(5, 3)
    # ids shape -> (1, 3)
    ids = torch.tensor([[2, 0, 2]])
    # embedded 是使用 ids 的每一个 ids[Batch_idx][seq_idx] 来查询 table
    #          shape -> (1, 3, 3)  
    embedded = table[ids]
    show('词表', table, True)
    show('查表', embedded, True)
    assert base(embedded) != base(table)
    torch.testing.assert_close(embedded[0, 2], table[2])

    # logits shape -> (1, 3, 5)
    logits = torch.arange(15, dtype=torch.float32).view(1, 3, 5)
    # last shape   -> (1, 5)
    last = logits[:, -1, :]
    # kept shape   -> (1, 1, 5)
    kept = logits[:, -1:, :]
    show('去掉 S', last, True)
    show('保留 S', kept, True)
    # logits[..., :2] shape -> (1, 3, 2)
    show('前两个词表列', logits[..., :2], True)
    assert base(last) == base(kept) == base(logits)
    torch.testing.assert_close(last.unsqueeze(1), kept)
    torch.testing.assert_close(kept.squeeze(1), last)

    # out shape       -> (1, 5)
    out = torch.tensor([[2, 0, 2, 4, 1]])
    # ids.shape[1] 的输出是：3
    # out[0, ids.shape[1]:] 的作用是取 out 中新增加的部分
    # input [2, 0, 2], out [2, 0, 2, 4, 1], generated [4, 1]
    # 语法： out[0, 3:] -> [4, 1], 解释
    #          0 -> 表示对 tensor out 的第 0 维度进行整数索引操作，操作后后消除维度0，只剩下维度 1 了
    #          3 -> 表示对 tensor out 的第 0 维度进行取元素 [3:4]
    generated = out[0, ids.shape[1]:]
    show('新增 ID', generated, True)
    assert generated.tolist() == [4, 1]
    # 练习 3：从 out 取新增 ID，同时保留 batch 轴。
    generated1 = out[:, ids.shape[1]:]
    show('新增 ID 保留 Batch 维度', generated1, True)
    assert generated1.tolist() == [[4, 1]]


def broadcasting():
    bias = torch.tensor([[1., 2., 3.]])
    expanded = bias.expand(2, 3)
    repeated = bias.repeat(2, 1)
    for name, tensor in [('bias', bias), ('expand', expanded), ('repeat', repeated)]:
        show(name, tensor, True, True)
    assert base(expanded) == base(bias) != base(repeated)
    assert expanded.stride(0) == 0
    x = torch.arange(1, 7, dtype=torch.float32).view(2, 3)
    show('x + bias', x + bias, True)
    torch.testing.assert_close(x + bias, x + repeated)
    bias[0, 0] = 10
    assert expanded[1, 0] == 10 and repeated[1, 0] == 1
    squares = x.square()
    wrong = squares.mean(dim=-1)
    try:
        x * wrong
    except RuntimeError as error:
        print('预期的广播失败:', error)
    else:
        raise AssertionError('末轴 3 与 2 不匹配')
    ms = squares.mean(dim=-1, keepdim=True)
    show('均方', ms, True)
    torch.testing.assert_close(ms, squares.sum(-1, keepdim=True) / x.size(-1))
    normalized = x * torch.rsqrt(ms + 1e-6)
    show('省略可学习权重的 RMSNorm', normalized, True)
    assert normalized.shape == x.shape
    # 练习 4：不重新计算 mean，把 wrong 修复为与 ms 同形同值。


def causal_attention(q, k, v):
    query_len, key_len = q.size(-2), k.size(-2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
    # 查询对应 K 的末尾几项；用绝对位置处理非方形 mask。
    positions = torch.arange(key_len - query_len, key_len)
    blocked = torch.arange(key_len)[None, :] > positions[:, None]
    masked = scores.masked_fill(blocked, -torch.inf)
    weights = torch.softmax(masked, dim=-1)
    output = torch.matmul(weights, v)
    for name, tensor in [('Q', q), ('K', k), ('V', v), ('Scores', scores),
                         ('Mask (True=禁用)', blocked), ('Softmax', weights), ('输出', output)]:
        show(name, tensor, name == 'Mask (True=禁用)')
    show('第一个头的概率', weights[0, 0], True)
    assert output.shape == (*q.shape[:-1], v.size(-1))
    assert (weights.masked_select(blocked) == 0).all()
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(scores[..., 0]))
    return output


def attention():
    torch.manual_seed(42)
    a = torch.tensor([[1, 2], [3, 4]])
    show('逐元素', a * a, True)
    show('矩阵乘', a @ a, True)
    assert (a * a)[0, 0] == 1 and (a @ a)[0, 0] == 7
    q = torch.randn(1, 2, 4, 2)
    k = torch.randn(1, 2, 4, 2)
    v = torch.randn(1, 2, 4, 3)
    print('Prefill：前 3 个位置')
    prefill = causal_attention(q[:, :, :3], k[:, :, :3], v[:, :, :3])
    torch.testing.assert_close(prefill[:, :, 0], v[:, :, 0])
    print('Decode：历史 3 + 当前 1')
    decode = causal_attention(q[:, :, -1:], k, v)
    # 取出 batch 0，三维 matmul 独立计算每个头的最后一行。
    scores = q[0, :, -1:] @ k[0].transpose(-2, -1)
    expected = torch.softmax(scores / math.sqrt(q.size(-1)), dim=-1) @ v[0]
    torch.testing.assert_close(decode[0], expected)
    # 练习 5：一次喂入全部 4 个位置，验证其末行与 decode 一致。


def split_and_cache():
    q = torch.arange(2 * 3 * 192).view(1, 2, 3, 192)
    plain, rotary = torch.split(q, [128, 64], dim=-1)
    combined = torch.cat([plain, rotary], dim=-1)
    for name, tensor in [('非旋转', plain), ('RoPE 部分', rotary), ('拼回', combined)]:
        show(name, tensor, memory=True)
    print('分界两侧:', plain[0, 0, 0, -1].item(), rotary[0, 0, 0, 0].item())
    assert base(plain) == base(rotary) == base(q) != base(combined)
    torch.testing.assert_close(combined, q)
    old_k = torch.arange(12).view(1, 2, 3, 2)
    old_v = old_k + 100
    new_k = torch.arange(12, 16).view(1, 2, 1, 2)
    new_v = new_k + 100
    keys = torch.cat([old_k, new_k], dim=-2)
    values = torch.cat([old_v, new_v], dim=-2)
    show('追加后的 K', keys, True)
    show('追加后的 V', values)
    show('stack 新轴', torch.stack([new_k, new_v], dim=0))
    assert keys.shape == values.shape == (1, 2, 4, 2)
    torch.testing.assert_close(keys[..., :-1, :], old_k)
    torch.testing.assert_close(values[..., -1:, :], new_v)
    # 练习 6：从 keys 切出最近两个位置并验证首尾。


def selection():
    logits = torch.tensor([[[9., 1., 0.], [2., 3., 8.]]])
    token = logits[:, -1, :].argmax(dim=-1)
    show('下一 Token', token, True)
    assert token.tolist() == [2]
    router = torch.tensor([[0., 4., 1., 2., 3., 7., 5., 6.],
                           [8., 1., 5., 4., 7., 2., 0., 3.]])
    probabilities = router.softmax(dim=-1)
    values, indices = probabilities.topk(2, dim=-1)
    selected = torch.gather(probabilities, dim=-1, index=indices)
    show('概率 values', values, True)
    show('专家编号 indices', indices, True)
    show('按编号回读', selected, True)
    torch.testing.assert_close(selected, values)
    assert indices.tolist() == [[5, 7], [0, 4]]
    # 练习 7：用相同 indices 回读 softmax 之前的 router 分数。


def main():
    sections = [layout, dimensions, indexing, broadcasting, attention, split_and_cache, selection]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', type=int, choices=range(1, len(sections) + 1))
    args = parser.parse_args()
    for number, run in enumerate(sections, start=1):
        if args.section is None or args.section == number:
            print(f'\n=== {number} {run.__name__} ===')
            run()
            print(f'第 {number} 节示例验证通过')


if __name__ == '__main__':
    main()
