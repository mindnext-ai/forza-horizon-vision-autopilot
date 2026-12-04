import torch
import torch.nn as nn

FC1_DIM = 256
N_WP_DIMS = 2
CTRL_LINE_SCALE = 3.0


class DrivingNet(nn.Module):
    def __init__(self, n_line_outputs=3, frame_stack=3, n_waypoints=9, n_slip_outputs=6):
        super().__init__()
        self.state_dim = 3
        self.fc1_dim = FC1_DIM
        self.n_line_outputs = n_line_outputs
        self.n_waypoints = n_waypoints
        self.n_slip_outputs = n_slip_outputs
        self.frame_stack = frame_stack
        self.ctrl_line_scale = CTRL_LINE_SCALE

        import torchvision
        try:
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        except Exception:
            net = torchvision.models.resnet18(weights=None)
        if frame_stack > 1:
            old = net.conv1
            net.conv1 = nn.Conv2d(
                3 * frame_stack, old.out_channels,
                kernel_size=old.kernel_size, stride=old.stride,
                padding=old.padding, bias=False,
            )
            with torch.no_grad():
                net.conv1.weight.copy_(old.weight.repeat(1, frame_stack, 1, 1) / frame_stack)
        self.conv = nn.Sequential(*list(net.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Sequential(
            nn.Linear(512 * 4 * 4, FC1_DIM), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.fc2 = nn.Sequential(
            nn.Linear(FC1_DIM + self.state_dim, 50), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.steer_head = nn.Linear(50, 1)
        self.throttle_head = nn.Linear(50, 1)
        self.line_head = nn.Linear(FC1_DIM, n_line_outputs)
        self.wp_head = nn.Sequential(
            nn.Linear(FC1_DIM, 128), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(128, N_WP_DIMS * n_waypoints),
        )
        self.wpspeed_head = nn.Sequential(
            nn.Linear(FC1_DIM + 1, 128), nn.ReLU(inplace=True), nn.Dropout(0.1),
            nn.Linear(128, n_waypoints),
        )
        self.slip_head = nn.Sequential(
            nn.Linear(50 + 2, 64), nn.ReLU(inplace=True), nn.Linear(64, n_slip_outputs),
        )
        ctrl_in = n_line_outputs + N_WP_DIMS * n_waypoints + n_waypoints + n_slip_outputs + 1
        self.ctrl_steer_mlp = nn.Sequential(
            nn.Linear(ctrl_in, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )
        self.ctrl_throttle_mlp = nn.Sequential(
            nn.Linear(ctrl_in, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )
        self.line_to_steer = nn.Linear(n_line_outputs, 1)
        nn.init.zeros_(self.line_to_steer.weight)
        nn.init.zeros_(self.line_to_steer.bias)

    def forward(self, image, state, action=None, ctrl_gt=None, ctrl_gt_mask=None,
                ctrl_line_mask=None):
        n_line = self.n_line_outputs
        x = self.conv(image)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        line = torch.tanh(self.line_head(x))
        wp = self.wp_head(x)
        wpspd = state[:, :1] + self.wpspeed_head(torch.cat([x, state[:, :1]], dim=1))
        x = torch.cat([x, state], dim=1)
        x = self.fc2(x)
        if action is None:
            action = torch.zeros(x.shape[0], 2, device=x.device, dtype=x.dtype)
        slip = self.slip_head(torch.cat([x, action], dim=1))
        steer = torch.tanh(self.steer_head(x))
        throttle = torch.tanh(self.throttle_head(x))

        scale = self.ctrl_line_scale
        line_d = line.detach() * scale
        geom = torch.cat([line_d, wp.detach(), wpspd.detach(), slip.detach()], dim=1)
        if ctrl_gt is not None:
            gt_line = ctrl_gt[:, :n_line] * scale
            gt_rest = ctrl_gt[:, n_line:]
            gt_scaled = torch.cat([gt_line, gt_rest], dim=1)
            if ctrl_gt_mask is not None:
                geom = ctrl_gt_mask * gt_scaled + (1.0 - ctrl_gt_mask) * geom
            if ctrl_line_mask is not None:
                lm = ctrl_line_mask
                geom = torch.cat([
                    lm * gt_line + (1.0 - lm) * geom[:, :n_line],
                    geom[:, n_line:],
                ], dim=1)
        ctrl_in = torch.cat([geom, state[:, :1]], dim=1)
        ctrl_steer = torch.tanh(
            self.ctrl_steer_mlp(ctrl_in) + self.line_to_steer(line.detach()))
        ctrl_throttle = torch.tanh(self.ctrl_throttle_mlp(ctrl_in))
        return torch.cat(
            [steer, throttle, line, wp, wpspd, slip, ctrl_steer, ctrl_throttle], dim=1)
