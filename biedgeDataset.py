import torch
import dgl
import numpy as np
import os


class MyHeteroDataSet:
    """支持双向相互作用边的异构图数据集类"""

    def __init__(self, save_path, ligands, residues, i_edges, labels, affinity_dict):
        """
        Args:
            save_path: 完整的保存路径，如 './output/train/1a0q.bin'
            ligands: 配体特征列表 [[c_size, c_features, c_edges, c_edge_feat], ...]
            residues: 残基特征列表 [[r_size, r_features, r_edges, r_edge_feat], ...]
            i_edges: 交互边列表 [{'r_to_l': [...], 'l_to_r': [...]}, ...]
            labels: 标签列表
            affinity_dict: 亲和力字典
        """
        self.save_path = save_path
        self.ligands = ligands
        self.residues = residues
        self.i_edges = i_edges
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.affinity_dict = affinity_dict
        self.graphs = []

        self._process_and_save()

    def _process_and_save(self):
        """处理图数据并保存"""
        def _edge_tensor(edge_list):
            if edge_list is None or len(edge_list) == 0:
                return torch.empty((2, 0), dtype=torch.int64)
            return torch.tensor(edge_list, dtype=torch.int64).transpose(1, 0)

        for mol, residue, interaction_dict, label in zip(self.ligands, self.residues,
                                                         self.i_edges, self.labels):
            # ===== 解包配体数据 =====
            c_size = mol[0]
            c_features = mol[1]
            c_edges_list = mol[2]
            c_edge_features = mol[3] if len(mol) > 3 else None

            # ===== 解包残基数据 =====
            r_size = residue[0]
            r_features = residue[1]
            r_edges_list = residue[2]
            r_edge_features = residue[3] if len(residue) > 3 else None

            # ===== 转换边索引 =====
            c_edges = _edge_tensor(c_edges_list)
            r_edges = _edge_tensor(r_edges_list)

            # ===== 获取双向相互作用边及距离 =====
            interaction_dict = interaction_dict or {}
            r_to_l_list = interaction_dict.get('r_to_l', [])
            l_to_r_list = interaction_dict.get('l_to_r', [])
            r_to_l_dists = interaction_dict.get('r_to_l_dists', None)
            l_to_r_dists = interaction_dict.get('l_to_r_dists', None)

            r_to_l_edges = _edge_tensor(r_to_l_list)
            l_to_r_edges = _edge_tensor(l_to_r_list)

            # ===== 构建异构图（双向相互作用）=====
            graph_data = {
                # 配体内部边：bond
                ('ligand_atom', 'bond', 'ligand_atom'): (c_edges[0], c_edges[1]),

                # 残基内部边：r_r_interation
                ('residue', 'r_r_interation', 'residue'): (r_edges[0], r_edges[1]),

                # 双向相互作用边
            }

            if r_to_l_edges.shape[1] > 0:
                graph_data[('residue', 'r_to_l', 'ligand_atom')] = (r_to_l_edges[0], r_to_l_edges[1])
            if l_to_r_edges.shape[1] > 0:
                graph_data[('ligand_atom', 'l_to_r', 'residue')] = (l_to_r_edges[0], l_to_r_edges[1])

            num_nodes = {
                'ligand_atom': c_size,
                'residue': r_size
            }

            g = dgl.heterograph(graph_data, num_nodes_dict=num_nodes)

            # ===== 添加节点特征 =====
            g.nodes['ligand_atom'].data['feat'] = torch.from_numpy(
                np.array(c_features, dtype=np.float32)
            )
            g.nodes['residue'].data['feat'] = torch.from_numpy(
                np.array(r_features, dtype=np.float32)
            )

            # ===== 添加配体边特征（23维）=====
            if c_edge_features is not None and len(c_edge_features) > 0:
                num_ligand_edges = c_edges.shape[1]
                if len(c_edge_features) != num_ligand_edges:
                    raise ValueError(
                        f"配体边特征数量不匹配: {len(c_edge_features)} 特征 vs {num_ligand_edges} 边"
                    )

                g.edges['bond'].data['feat'] = torch.from_numpy(
                    np.array(c_edge_features, dtype=np.float32)
                )

            # ===== 添加口袋边特征（429维）=====
            if r_edge_features is not None and len(r_edge_features) > 0:
                num_residue_edges = r_edges.shape[1]

                if len(r_edge_features) != num_residue_edges:
                    raise ValueError(
                        f"口袋边特征数量不匹配: {len(r_edge_features)} 特征 vs {num_residue_edges} 边"
                    )

                g.edges['r_r_interation'].data['feat'] = torch.from_numpy(
                    np.array(r_edge_features, dtype=np.float32)
                )

            # ===== 添加交互边距离特征（1维，供距离门控使用）=====
            if 'r_to_l' in g.etypes and r_to_l_dists is not None and len(r_to_l_dists) > 0:
                g.edges['r_to_l'].data['dist'] = torch.tensor(
                    r_to_l_dists, dtype=torch.float32
                ).unsqueeze(1)  # [E, 1]

            if 'l_to_r' in g.etypes and l_to_r_dists is not None and len(l_to_r_dists) > 0:
                g.edges['l_to_r'].data['dist'] = torch.tensor(
                    l_to_r_dists, dtype=torch.float32
                ).unsqueeze(1)  # [E, 1]

            # ===== 添加结合位点标签（全原子5Å，逐残基二分类）=====
            bs_labels = interaction_dict.get('bs_labels', None)
            if bs_labels is not None and len(bs_labels) > 0:
                g.nodes['residue'].data['bs_label'] = torch.tensor(
                    bs_labels, dtype=torch.float32
                )  # [N_residue]

            self.graphs.append(g)

        self._save()

    def _save(self):
        """保存图数据到文件"""
        parent_dir = os.path.dirname(self.save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

        dgl.save_graphs(self.save_path, self.graphs, labels={'labels': self.labels})

    @staticmethod
    def load(file_path):
        """加载保存的图数据"""
        graphs, labels = dgl.load_graphs(file_path)
        return graphs, labels['labels']


class ComplexDataLoader:
    """批量加载数据加载器"""

    def __init__(self, data_dir, batch_size=32, shuffle=True):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bin_files = [f for f in os.listdir(data_dir) if f.endswith('.bin')]

        if self.shuffle:
            import random
            random.shuffle(self.bin_files)

    def __iter__(self):
        batch_graphs = []
        batch_labels = []

        for bin_file in self.bin_files:
            file_path = os.path.join(self.data_dir, bin_file)
            graphs, labels = MyHeteroDataSet.load(file_path)

            batch_graphs.extend(graphs)
            batch_labels.append(labels)

            if len(batch_graphs) >= self.batch_size:
                yield batch_graphs[:self.batch_size], torch.cat(batch_labels[:self.batch_size])
                batch_graphs = batch_graphs[self.batch_size:]
                batch_labels = batch_labels[self.batch_size:]

        if batch_graphs:
            yield batch_graphs, torch.cat(batch_labels)

    def __len__(self):
        return (len(self.bin_files) + self.batch_size - 1) // self.batch_size


# ===== 测试工具 =====
def inspect_graph(graph):
    """检查图结构（支持双向相互作用边）"""
    print("=" * 60)
    print("图结构信息:")
    print(f"节点类型: {graph.ntypes}")
    print(f"边类型: {graph.etypes}")

    for ntype in graph.ntypes:
        print(f"\n{ntype} 节点:")
        print(f"  数量: {graph.num_nodes(ntype)}")
        if 'feat' in graph.nodes[ntype].data:
            feat = graph.nodes[ntype].data['feat']
            print(f"  特征维度: {feat.shape}")
            print(f"  特征范围: [{feat.min():.4f}, {feat.max():.4f}]")

    print("\n边类型详情:")
    for etype in graph.canonical_etypes:
        src_type, edge_type, dst_type = etype
        num_edges = graph.num_edges(etype)
        print(f"\n{edge_type} ({src_type} -> {dst_type}):")
        print(f"  边数量: {num_edges}")

        if 'feat' in graph.edges[etype].data:
            edge_feat = graph.edges[etype].data['feat']
            print(f"  边特征维度: {edge_feat.shape}")
            print(f"  特征范围: [{edge_feat.min():.4f}, {edge_feat.max():.4f}]")

            # ===== 对称性检查（仅针对 r_r_interation）=====
            if edge_type == 'r_r_interation':
                edges_src, edges_dst = graph.edges(etype=etype)
                print(f"\n  口袋边对称性检查（前5对）:")
                checked = set()
                count = 0

                for idx in range(num_edges):
                    if count >= 5:
                        break

                    i = edges_src[idx].item()
                    j = edges_dst[idx].item()

                    if i > j or (i, j) in checked:
                        continue

                    # 找到反向边
                    reverse_idx = None
                    for k in range(num_edges):
                        if edges_src[k].item() == j and edges_dst[k].item() == i:
                            reverse_idx = k
                            break

                    if reverse_idx is not None:
                        feat_ij = edge_feat[idx]
                        feat_ji = edge_feat[reverse_idx]

                        # 计算对称部分（前405维）和方向部分（后24维）
                        sym_same = torch.allclose(feat_ij[:405], feat_ji[:405], atol=1e-6)
                        dir_same = torch.allclose(feat_ij[405:], feat_ji[405:], atol=1e-6)

                        print(f"    边({i},{j}) vs 边({j},{i}):")
                        print(f"      对称部分(0:405): {'相同✓' if sym_same else '不同✗'}")
                        print(f"      方向部分(405:429): {'相同' if dir_same else '不同✓'}")

                        checked.add((i, j))
                        count += 1

            # ===== 检查双向相互作用边的对应关系 =====
            if edge_type == 'r_to_l':
                print("\n  检查双向相互作用边对应关系:")
                l_to_r_etype = ('ligand_atom', 'l_to_r', 'residue')

                if l_to_r_etype in graph.canonical_etypes:
                    r_to_l_src, r_to_l_dst = graph.edges(etype=etype)
                    l_to_r_src, l_to_r_dst = graph.edges(etype=l_to_r_etype)

                    print(f"    r_to_l 边数: {len(r_to_l_src)}")
                    print(f"    l_to_r 边数: {len(l_to_r_src)}")

                    # 验证对应关系（前5条）
                    for i in range(min(5, len(r_to_l_src))):
                        r_src = r_to_l_src[i].item()
                        r_dst = r_to_l_dst[i].item()

                        # 在 l_to_r 中查找反向边
                        found = False
                        for j in range(len(l_to_r_src)):
                            if l_to_r_src[j].item() == r_dst and l_to_r_dst[j].item() == r_src:
                                print(f"    ✓ r_to_l({r_src},{r_dst}) <-> l_to_r({r_dst},{r_src})")
                                found = True
                                break

                        if not found:
                            print(f"    ✗ r_to_l({r_src},{r_dst}) 缺少对应的反向边")
        else:
            print(f"  无边特征")

    print("=" * 60)


def test_dataset(bin_file_path):
    """测试单个文件"""
    print(f"\n测试文件: {bin_file_path}")
    graphs, labels = MyHeteroDataSet.load(bin_file_path)

    print(f"图数量: {len(graphs)}")
    print(f"标签: {labels}")

    if graphs:
        inspect_graph(graphs[0])


def test_data_loader(data_dir, batch_size=2):
    """测试数据加载器"""
    print(f"\n测试数据加载器: {data_dir}")
    loader = ComplexDataLoader(data_dir, batch_size=batch_size, shuffle=False)

    print(f"总批次数: {len(loader)}")

    for batch_idx, (batch_graphs, batch_labels) in enumerate(loader):
        print(f"\n批次 {batch_idx + 1}:")
        print(f"  图数量: {len(batch_graphs)}")
        print(f"  标签: {batch_labels}")

        if batch_idx == 0:
            inspect_graph(batch_graphs[0])

        break


if __name__ == "__main__":
    test_dir = "../DataSet_New/processed_drug_edges/train"

    if os.path.exists(test_dir):
        bin_files = [f for f in os.listdir(test_dir) if f.endswith('.bin')]
        if bin_files:
            print(f"找到 {len(bin_files)} 个bin文件")
            test_file = os.path.join(test_dir, bin_files[0])
            test_dataset(test_file)
            test_data_loader(test_dir, batch_size=2)
        else:
            print(f"目录 {test_dir} 中没有找到bin文件")
    else:
        print(f"测试目录 {test_dir} 不存在")
