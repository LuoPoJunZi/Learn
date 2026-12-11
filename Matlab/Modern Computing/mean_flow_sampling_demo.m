function diagnostics = mean_flow_sampling_demo()
% MEAN_FLOW_SAMPLING_DEMO Compare analytic mean velocity with Euler sampling.
% Time starts at 1 (noise) and runs backward to 0 (target data).

targetMean = [2, -1];
targetStd = [0.6, 1.3];
stream = RandStream('mt19937ar', 'Seed', 17);
noise = randn(stream, 300, 2);
exact = targetMean + noise .* targetStd;

average = mean_velocity(noise, 0, 1, targetMean, targetStd);
oneStep = noise - average;
stepCounts = [1, 4, 16, 64];
eulerErrors = zeros(size(stepCounts));
for index = 1:numel(stepCounts)
    count = stepCounts(index);
    position = noise;
    for step = 1:count
        time = 1 - (step - 1) / count;
        velocity = instantaneous_velocity(position, time, targetMean, targetStd);
        position = position - velocity / count;
    end
    eulerErrors(index) = rmse(position, exact);
end

% Hold the earlier time fixed and differentiate along the analytic trajectory.
earlier = 0.23;
time = 0.71;
delta = 1e-5;
position = gaussian_state(noise, time, targetMean, targetStd);
value = mean_velocity(position, earlier, time, targetMean, targetStd);
positionPlus = gaussian_state(noise, time + delta, targetMean, targetStd);
positionMinus = gaussian_state(noise, time - delta, targetMean, targetStd);
averagePlus = mean_velocity(positionPlus, earlier, time + delta, targetMean, targetStd);
averageMinus = mean_velocity(positionMinus, earlier, time - delta, targetMean, targetStd);
derivative = (averagePlus - averageMinus) / (2 * delta);
instant = instantaneous_velocity(position, time, targetMean, targetStd);
residual = value + (time - earlier) * derivative - instant;

diagnostics.meanVelocityRMSE = rmse(oneStep, exact);
diagnostics.eulerStepCounts = stepCounts;
diagnostics.eulerRMSE = eulerErrors;
diagnostics.identityMaxError = max(abs(residual(:)));
assert(diagnostics.meanVelocityRMSE < 1e-12, 'Analytic one-step map disagrees.');
assert(diagnostics.identityMaxError < 1e-7, 'MeanFlow identity residual is too large.');

fprintf('Analytic average velocity, 1 evaluation: RMSE %.3e\n', ...
    diagnostics.meanVelocityRMSE);
for index = 1:numel(stepCounts)
    fprintf('Instantaneous velocity, %2d Euler steps: RMSE %.3e\n', ...
        stepCounts(index), eulerErrors(index));
end
fprintf('MeanFlow identity residual (max): %.3e\n', diagnostics.identityMaxError);

figure('Name', 'One-step mean velocity and Euler sampling');
subplot(1, 2, 1);
scatter(noise(:, 1), noise(:, 2), 15, 'filled');
hold on;
scatter(oneStep(:, 1), oneStep(:, 2), 15, 'filled');
hold off;
axis equal;
grid on;
xlabel('Coordinate 1');
ylabel('Coordinate 2');
title('Noise and one-step samples');
legend('Noise', 'One-step samples', 'Location', 'best');

subplot(1, 2, 2);
loglog(stepCounts, eulerErrors, 'o-', 'LineWidth', 1.5);
grid on;
xlabel('Euler steps');
ylabel('Endpoint RMSE');
title('Instantaneous velocity integration');
end

function scale = gaussian_scale(time, targetStd)
scale = sqrt(time^2 + (1 - time)^2 * targetStd.^2);
end

function position = gaussian_state(noise, time, targetMean, targetStd)
position = (1 - time) * targetMean + noise .* gaussian_scale(time, targetStd);
end

function velocity = instantaneous_velocity(position, time, targetMean, targetStd)
scale = gaussian_scale(time, targetStd);
slope = (time - (1 - time) * targetStd.^2) ./ scale.^2;
velocity = -targetMean + (position - (1 - time) * targetMean) .* slope;
end

function velocity = mean_velocity(position, earlier, time, targetMean, targetStd)
scaleNow = gaussian_scale(time, targetStd);
scaleEarlier = gaussian_scale(earlier, targetStd);
% Rationalize the scale difference so nearby endpoints avoid cancellation.
scaleRate = (time + earlier - (2 - time - earlier) * targetStd.^2) ...
    ./ (scaleNow + scaleEarlier);
noiseCoordinate = (position - (1 - time) * targetMean) ./ scaleNow;
velocity = -targetMean + noiseCoordinate .* scaleRate;
end

function errorValue = rmse(prediction, reference)
errorValue = sqrt(mean((prediction(:) - reference(:)).^2));
end
