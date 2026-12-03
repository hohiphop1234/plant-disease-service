import numpy as np
import pytest

from src.ood.scores import Mahalanobis


def test_ood_head_matches_numpy_mahalanobis():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models.classifier import build_model
    from src.models.ood_head import ClassifierWithOOD

    torch.manual_seed(0)
    net = build_model("resnet18", 4, pretrained=False).eval()
    body = torch.nn.Sequential(*list(net.children())[:-1])
    with torch.no_grad():
        x_fit = torch.randn(64, 3, 64, 64)
        f_fit = body(x_fit).flatten(1).numpy()
    maha = Mahalanobis(normalize=True).fit(f_fit, np.arange(64) % 4)
    head = ClassifierWithOOD(net, maha.means, maha.prec).eval()
    x = torch.randn(5, 3, 64, 64)
    with torch.no_grad():
        logits, score = head(x)
        ref_logits = net(x)
        ref = maha.score(body(x).flatten(1).numpy())
    assert torch.allclose(logits, ref_logits, atol=1e-5)
    np.testing.assert_allclose(score.numpy(), ref, rtol=1e-3, atol=1e-3)
