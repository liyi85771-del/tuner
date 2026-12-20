import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMLP(nn.Module):
    """Standard feedforward NN with Relu activations.
    Layers should include both input and output dimensions."""

    def __init__(self, layers):
        super().__init__()
        layer_list = []
        for i, o in zip(layers[:-1], layers[1:]):
            layer_list += [nn.Linear(i, o), nn.ReLU()]
        layer_list = layer_list[:-1]
        self.f = nn.Sequential(*layer_list)

    def forward(self, x):
        return self.f(x)


class SimpleAttn(nn.Module):
    """Embeds input and applies a single softmax based attention on the output.
    Returns either the output, or the output together with the attention mask.
    """

    def __init__(self, embed_layers, attn_layers):
        super().__init__()
        assert embed_layers[0] == attn_layers[0]

        attn_layers = tuple(attn_layers[:-1]) + (2 * attn_layers[-1],)

        self.embed = SimpleMLP(embed_layers)
        self.KQ = SimpleMLP(attn_layers)

    def forward(self, x):
        return self.forward_with_mask(x)[0]

    def forward_with_mask(self, x):
        embs = self.embed(x)
        K, Q = torch.chunk(self.KQ(x), chunks=2, dim=-1)
        A = F.softmax(Q.bmm(K.transpose(1, 2)), 2)

        output = A.bmm(embs)  # + embs
        return output, A


class MultipleSimpleAttn(nn.Module):
    def __init__(self, embed_layers, attn_layers, num_simple_attn=1):
        super().__init__()
        self.attns = nn.ModuleList(
            [SimpleAttn(embed_layers, attn_layers) for i in range(num_simple_attn)]
        )

    def forward(self, x):
        return self.forward_with_mask(x)[0]

    def forward_with_mask(self, x):
        outputs, masks = [], []
        for attn in self.attns:
            o, m = attn.forward_with_mask(x)
            outputs.append(o)
            masks.append(m)

        outputs = torch.stack(outputs)
        masks = torch.stack(masks)

        return torch.mean(outputs, dim=0), torch.mean(masks, dim=0)


class SimpleStackedAttn(nn.Module):
    """Stacks SimpleAttn blocks to make a `deep attention` model"""

    def __init__(
        self,
        in_features,
        out_features,
        num_attn_blocks=2,
        num_hidden_layers=2,
        num_hidden_units=512,
        num_heads=1,
    ):
        super().__init__()

        layers1 = (in_features,) + (num_hidden_units,) * (num_hidden_layers - 1)
        layers2 = (num_hidden_units,) * num_hidden_layers

        blocks = [MultipleSimpleAttn(layers1, layers1, num_simple_attn=num_heads)]
        for block in range(num_attn_blocks - 1):
            blocks.append(
                MultipleSimpleAttn(layers2, layers2, num_simple_attn=num_heads)
            )

        output_projection = nn.Linear(num_hidden_units, out_features)
        self.f = nn.Sequential(*blocks, output_projection)

        self.in_features = in_features

    def forward(self, x):
        """
        Args:
          x with shape (batch, num_components, in_features)
        Returns:
          y with shape (batch, num_components, out_features)
        """
        return self.f(x)

    def forward_with_mask(self, x):
        """
        Args:
          x with shape (batch, num_components, in_features)
        Returns:
          y with shape (batch, num_components, out_features)
          mask with shape (batch, num_components, num_components)
        """

        mask = torch.eye(x.size(1), device=x.device)[None].repeat(x.size(0), 1, 1)

        for module in self.f:
            if type(module) in [SimpleAttn, MultipleSimpleAttn]:
                x, m = module.forward_with_mask(x)
                mask = mask.bmm(m.transpose(1, 2))
            else:
                x = module(x)

        return x, mask
