% Room dimensions (in meters)
lx = 809 / 100;  % cm to m
ly = 702 / 100;  % cm to m
lz = 275 / 100;  % cm to m

% Pillar dimensions (in meters)
pillar_x_min = 44 / 100;  % cm to m
pillar_x_max =  (44 + 114) / 100;% cm to m
pillar_y_min = 98 /100;  % cm to m
pillar_y_max =  (98 + 112) / 100;  % cm to m

% Light source position (in meters)
light_source_position = [110, 632, 118] / 100;  % cm to m

% Receiver positions (in meters)
T1 = [183, 580, 92.5] / 100;
T2 = [343, 580, 92.5] / 100;
T3 = [503, 580, 92.5] / 100;
T4 = [170, 420, 92.5] / 100;
T5 = [330, 420, 92.5] / 100;
T6 = [490, 420, 92.5] / 100;
T7 = [158, 290, 92.5] / 100;
T8 = [318, 240, 92.5] / 100;
T9 = [478, 240, 92.5] / 100;

receivers = [T1; T2; T3; T4; T5; T6; T7; T8; T9];

% Parameters
C = 3e8 * 1e-9;  % Time resolution (in ns)
theta = 55;      % Half-power angle (light source's emission angle)
m = -log10(2) / log10(cosd(theta));  % Lambertian emission order
Adet = 0.0000636;     % Detector effective area (in m^2)
rho = 0.7;       % Reflection coefficient
delta_t = 1 / 2; % Time resolution (in ns)
FOV_PD = 180;    % PD's FOV (receiver's angle, in degrees)
Pt = 0.5;

% Initialize a matrix to store received power for each receiver at different angles
rotation_angles = 0:45:315;  % Rotation angles (in degrees)
received_power_at_angles = zeros(length(receivers), length(rotation_angles));  % 9 receivers x 8 angles

% Define a function for rotating the orientation vector around the z-axis
rotate_orientation_z = @(orientation, angle) ...
    [orientation(1) * cosd(angle) - orientation(2) * sind(angle), ...
     orientation(1) * sind(angle) + orientation(2) * cosd(angle), ...
     orientation(3)];

% Function to calculate the angle between two vectors
angle_between_vectors = @(vec1, vec2) ...
    acosd(dot(vec1, vec2) / (norm(vec1) * norm(vec2)));  % Angle in degrees

% Loop over each receiver and calculate received power for each rotation angle
for idx = 1:size(receivers, 1)
    receiver_position = receivers(idx, :);
    
    % Initial orientation vector (facing the positive y-axis)
    initial_orientation = [0, 1, 0];  % Facing the positive y-axis
    
    for angle_idx = 1:length(rotation_angles)
        angle = rotation_angles(angle_idx);  % Current rotation angle
        
        % Rotate the orientation around the z-axis (clockwise)
        rotated_orientation = rotate_orientation_z(initial_orientation, angle);
        
        % Distance from light source to receiver
        D1 = sqrt(sum((light_source_position - receiver_position).^2));  % Euclidean distance
        
        % Calculate direction vector from light source to receiver
        light_to_receiver = receiver_position - light_source_position;
        
        % Calculate emission angle (phi) - angle between light source normal and light-to-receiver vector
        % Assuming light source normal points downward (negative z-direction)
        light_normal = [0, 0, -1];
        cosphi = max(0, dot(light_normal, light_to_receiver) / (norm(light_normal) * norm(light_to_receiver)));
        
        % Calculate incidence angle (psi) - angle between receiver normal and receiver-to-light vector
        receiver_to_light = light_source_position - receiver_position;
        psi = angle_between_vectors(receiver_to_light, rotated_orientation);
        cospsi = max(0, cosd(psi));  % Ensure non-negative cosine value
        
        % LOS (line-of-sight) path delay calculation
        tau0 = D1 / C;  % Propagation delay (in ns)
        
        % Calculate received power for LOS path only if within FOV
        if psi <= FOV_PD
            received_power = Pt * (m + 1) * Adet * cosphi^m * cospsi / (2 * pi * D1^2);
        else
            received_power = 0;
        end

        % Store the received power for the current rotation angle
        received_power_at_angles(idx, angle_idx) = max(0, received_power);  % Ensure non-negative
    end
end

% Plot the received power variation with angle for each receiver
figure;
for idx = 1:size(receivers, 1)
    subplot(3, 3, idx);  % Create 3x3 subplots
    bar(rotation_angles, received_power_at_angles(idx, :));  % Bar chart for each receiver
    title(['Receiver ', num2str(idx)]);
    xlabel('Rotation Angle (degrees)');
    ylabel('Received Power (W)');
    grid on;
end

%% ============ Measured data (add after P_total is ready) ==============
% Angles (deg, clockwise) must match simulation
angles_meas = [0 45 90 135 180 225 270 315];

% Measured matrix (rows=RX #1..#9, cols=angles 0..315)  —— 单位：mW
meas_uW = [
    1.16  2.72  1.80  0.49  0.27  0.13  0.05  0.03;
    0.02  0.07  0.16  0.17  0.11  0.06  0.03  0.02;
    0.02  0.05  0.10  0.10  0.06  0.04  0.04  0.03;
    2.23  2.03  0.51  0.26  0.20  0.10  0.06  0.89;
    0.19  0.44  0.35  0.15  0.10  0.06  0.03  0.03;
    0.04  0.12  0.17  0.10  0.06  0.05  0.04  0.02;
    1.25  0.98  0.25  0.32  0.26  0.12  0.06  0.46;
    0.34  0.48  0.25  0.09  0.09  0.07  0.05  0.07;
    0.11  0.20  0.16  0.08  0.07  0.05  0.04  0.03
];

% 如果实测单位为 mW ——> 转为 W；若已为 W，请改成：meas_W = meas_mW;
meas_W = meas_uW * 1e-6;

% （可选）检查角度一致性
if ~isequal(angles_meas(:), angles_deg(:))
    warning('Measured angles do not match simulation angles. Reorder or interpolate if needed.');
end

%% ============ Plot: Simulation vs Measurement, 9 subplots ==============
P_total = received_power_at_angles;
figure('Color','w','Name','Simulation vs Measurement (Power)');
for ri = 1:size(P_total,1)
    subplot(3,3,ri);
    % 组合为 N×2 的分组柱状图：第一列=仿真，第二列=实测
    Y = [P_total(ri,:).', meas_W(ri,:).'];   % [8 x 2]
    hb = bar(angles_deg, Y, 'grouped');
    grid on;
    xlabel('PD rotation angle (deg, CW)');
    ylabel('Power (W)');
    title(sprintf('Receiver %d', ri));

    % 仅在第一个子图放图例，风格与前面一致
    if ri == 1
        legend({'Simulation (LOS)', 'Measurement'}, 'Location','northeast');
    end

    % （可选）给出简单误差指标，标在图内右上角
    sim = P_total(ri,:);  meas = meas_W(ri,:);
    if any(meas>0)
        mape = mean(abs(sim - meas) ./ max(meas, eps)) * 100;
        text(0.98,0.90, sprintf('MAPE=%.1f%%', mape), ...
            'Units','normalized','HorizontalAlignment','right');
    end
end


