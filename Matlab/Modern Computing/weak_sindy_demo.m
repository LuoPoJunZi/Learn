function diagnostics = weak_sindy_demo()
% WEAK_SINDY_DEMO Recover sparse logistic dynamics from noisy trajectories.

rate = 1.2;
time = (0:0.01:3)';
initialValues = [0.08, 0.21, 0.45];
truth = logistic_state(time, initialValues, rate);
stream = RandStream('mt19937ar', 'Seed', 31);
measured = truth + 0.0015 * randn(stream, size(truth));

windowHalfSamples = 40;
centers = (1 + windowHalfSamples):20:(numel(time) - windowHalfSamples);
[design, response] = weak_system(time, measured, centers, windowHalfSamples);
coefficients = sparse_fit(design, response, 0.15);
[cleanDesign, cleanResponse] = weak_system(time, truth, centers, windowHalfSamples);
cleanCoefficients = sparse_fit(cleanDesign, cleanResponse, 0.15);

% A new initial condition stays out of the sparse regression.
heldInitial = 0.32;
[~, prediction] = ode45(@(~, state) library(state) * coefficients, time, heldInitial);
heldTruth = logistic_state(time, heldInitial, rate);
diagnostics.coefficients = coefficients;
diagnostics.cleanCoefficients = cleanCoefficients;
diagnostics.validationRMSE = sqrt(mean((prediction - heldTruth).^2));

fprintf('Candidate term | clean coefficient | noisy coefficient\n');
names = {'1', 'x', 'x^2', 'x^3'};
for index = 1:numel(names)
    fprintf('%14s | %17.5f | %17.5f\n', ...
        names{index}, cleanCoefficients(index), coefficients(index));
end
fprintf('New trajectory RMSE: %.6f\n', diagnostics.validationRMSE);
assert(norm(cleanCoefficients - [0; rate; -rate; 0], inf) < 1e-3, ...
    'The clean example should recover the logistic equation.');
assert(all(coefficients([1, 4]) == 0) && ...
    norm(coefficients - [0; rate; -rate; 0], inf) < 0.15, ...
    'The default noisy example should recover the two active terms.');
assert(diagnostics.validationRMSE < 0.02, 'New trajectory should match the reference.');

figure('Name', 'Weak-form sparse dynamics identification');
subplot(1, 2, 1);
plot(time, measured, '.', 'MarkerSize', 4);
grid on;
xlabel('Time');
ylabel('State x');
title('Noisy trajectories used for fitting');
subplot(1, 2, 2);
plot(time, heldTruth, 'k-', time, prediction, '--', 'LineWidth', 1.5);
grid on;
xlabel('Time');
ylabel('State x');
title('Held-out initial condition');
legend('Analytic reference', 'Identified ODE', 'Location', 'southeast');
end

function states = logistic_state(time, initial, rate)
states = 1 ./ (1 + exp(-rate * time) .* (1 ./ initial - 1));
end

function terms = library(states)
terms = [ones(size(states)), states, states.^2, states.^3];
end

function [design, response] = weak_system(time, states, centers, halfSamples)
rowCount = numel(centers) * size(states, 2);
design = zeros(rowCount, 4);
response = zeros(rowCount, 1);
row = 0;
for trajectory = 1:size(states, 2)
    for center = centers
        indices = (center - halfSamples):(center + halfSamples);
        localTime = time(indices);
        halfWidth = (localTime(end) - localTime(1)) / 2;
        normalizedTime = linspace(-1, 1, numel(indices))';
        window = (1 - normalizedTime.^2).^4;
        derivative = -8 * normalizedTime .* (1 - normalizedTime.^2).^3 / halfWidth;
        localState = states(indices, trajectory);
        row = row + 1;
        design(row, :) = trapz(localTime, window .* library(localState), 1);
        % Integration by parts moves the derivative onto the known test function.
        response(row) = -trapz(localTime, derivative .* localState);
    end
end
end

function coefficients = sparse_fit(design, response, threshold)
coefficients = design \ response;
active = true(size(coefficients));
while true
    keep = active & abs(coefficients) >= threshold;
    if isequal(keep, active)
        return
    end
    active = keep;
    coefficients(:) = 0;
    if any(active)
        coefficients(active) = design(:, active) \ response;
    end
end
end
