class NPSCalculator(nn.Module):
    """NMSCalculator: calculates the non-printability score of a patch.

    Module providing the functionality necessary to calculate the non-printability score (NMS) of an adversarial patch.

    """

    def __init__(self, printability_file, patch_size):
        """
        初始化NPSCalculator类。

        参数:
            printability_file (str): 包含可打印颜色三元组的文件路径。
            patch_size (tuple): 补丁的尺寸，格式为 (channels, height, width)。
        """
        super(NPSCalculator, self).__init__()
        self.printability_array = nn.Parameter(self.get_printability_array(printability_file, patch_size),
                                               requires_grad=False)

    def forward(self, adv_patch):
        """
        前向传播，计算对抗补丁的非可打印性得分(NPS)。

        参数:
            adv_patch (tensor): 对抗补丁张量，形状为 [channels, height, width]。

        返回值:
            tensor: 标量，表示归一化后的非可打印性得分。
        """
        # 计算补丁颜色与可打印颜色数组之间的欧几里得距离
        color_dist = (adv_patch - self.printability_array + 0.000001)
        color_dist = color_dist ** 2
        color_dist = torch.sum(color_dist, 4) + 0.000001
        color_dist = torch.sqrt(color_dist)
        # 只保留最小的距离
        color_dist_prod = torch.min(color_dist, 0)[0]
        # 通过对所有像素求和来计算NPS
        nps_score = torch.sum(color_dist_prod, 0)
        nps_score = torch.sum(nps_score, 0)
        nps_score = torch.sum(nps_score, 0)
        return nps_score / torch.numel(adv_patch)

    def get_printability_array(self, printability_file, size):
        """
        从文件中读取可打印颜色三元组，并构建用于计算NPS的张量数组。

        参数:
            printability_file (str): 包含可打印颜色三元组的文件路径。
            size (tuple): 补丁的尺寸，格式为 (channels, height, width)。

        返回值:
            tensor: 可打印颜色数组，形状为 [num_triplets, height, width, channels]。
        """
        printability_list = []

        # 读取可打印颜色三元组并放入列表中
        with open(printability_file) as f:
            for line in f:
                printability_list.append(line.split(","))

        printability_array = []
        for printability_triplet in printability_list:
            printability_imgs = []
            red, green, blue = printability_triplet
            printability_imgs.append(np.full((size[0], size[1], size[2]), red))
            printability_imgs.append(np.full((size[0], size[1], size[2]), green))
            printability_imgs.append(np.full((size[0], size[1], size[2]), blue))
            printability_array.append(printability_imgs)
        printability_array = np.asarray(printability_array)  #
        printability_array = np.float32(printability_array)
        pa = torch.from_numpy(printability_array).permute(0, 2, 3, 4, 1)
        return pa


class TotalVariation_3d(nn.Module):
    """
    TotalVariation_3d: 计算三维网格上补丁的总变差（Total Variation）。

    该类用于计算三维网格模型上对抗补丁的总变差损失，通过计算相邻面之间的差异来实现。
    总变差是一种正则化项，用于保持补丁的平滑性。

    参数:
        mesh (pytorch3d.Meshes): 包含网格信息的PyTorch3D网格对象
        target_face_id (list or tensor): 目标面的索引列表
    """

    def __init__(self, mesh, target_face_id):
        """
        初始化TotalVariation_3d类。

        参数:
            mesh (pytorch3d.Meshes): 包含网格信息的PyTorch3D网格对象。
            target_face_id (list or tensor): 目标面的索引列表。
        """
        super(TotalVariation_3d, self).__init__()

        # 获取网格的基本信息
        FtoE_id = mesh[0].faces_packed_to_edges_packed().cpu()
        EtoV_id = mesh[0].edges_packed().cpu()
        V = mesh[0].verts_packed()
        num_of_edges = EtoV_id.shape[0]
        num_of_target_faces = len(target_face_id)

        # 构建边与面的对应关系
        EtoF_idx1 = -1 * torch.ones((num_of_edges), dtype=torch.long)
        EtoF_idx2 = -1 * torch.ones((num_of_edges), dtype=torch.long)

        # 为每个目标面的每条边建立面索引映射
        for i in range(num_of_target_faces):
            for each in FtoE_id[target_face_id[i]]:
                if EtoF_idx1[each] == -1:
                    EtoF_idx1[each] = i
                else:
                    EtoF_idx2[each] = i

        # 移除不属于目标面的边
        valid_id = ~((EtoF_idx1 == -1) | (EtoF_idx2 == -1))
        EtoF_idx = torch.stack((EtoF_idx1[valid_id], EtoF_idx2[valid_id]), dim=1)
        self.face_to_edges_idx = EtoF_idx.cuda()

        # 计算有效边的长度
        valid_edge = EtoV_id[valid_id, :]
        self.edge_len = torch.norm(V[valid_edge[:, 0], :] - V[valid_edge[:, 1], :], dim=1).cuda()

    def forward(self, adv_patch):
        """
        前向传播，计算总变差损失

        参数:
            adv_patch (tensor): 对抗补丁张量，形状为 [num_faces, channels, height, width]

        返回值:
            tensor: 标量，表示总变差损失值
        """
        f1 = adv_patch[self.face_to_edges_idx[:, 0], :, :, :]
        f2 = adv_patch[self.face_to_edges_idx[:, 1], :, :, :]
        tv = torch.sum(self.edge_len[:, None, None, None] * torch.abs(f1 - f2))
        return tv / adv_patch.shape[0]
