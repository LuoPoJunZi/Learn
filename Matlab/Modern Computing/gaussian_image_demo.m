function diagnostics = gaussian_image_demo()
% Fit RGB coefficients for two fixed grids of 2-D Gaussian splats.
% No input files, random numbers or toolboxes are required.
[x, y] = meshgrid(linspace(0, 1, 96), linspace(0, 1, 64));
target = cat(3, 0.25 + 0.65*y, 0.56 + 0.25*y, 0.85 - 0.22*y);
sun = (x - 0.72).^2 + (y - 0.30).^2 < 0.12^2;
hills = y > 0.60 + 0.11*sin(7*x);
near = y > 0.80 - 0.08*cos(9*x);
target = paint(target, sun, [1.00 0.95 0.58]);
target = paint(target, hills, [0.15 0.49 0.47]);
target = paint(target, near, [0.06 0.25 0.31]);

figure('Name', 'Fixed Gaussian image fitting', 'Color', 'w');
subplot(1, 3, 1);
image(target);
axis image off
title('Target');

gridSizes = [6, 16];
diagnostics.counts = gridSizes.^2;
diagnostics.rmse = zeros(size(gridSizes));
for i = 1:numel(gridSizes)
    n = gridSizes(i);
    [cx, cy] = meshgrid(linspace(0, 1, n));
    sigma = 0.65 / (n - 1);
    % Each row represents a pixel; each column represents a Gaussian.
    basis = zeros(numel(x), n^2);
    for j = 1:n^2
        distance2 = (x - cx(j)).^2 + (y - cy(j)).^2;
        basis(:, j) = exp(-distance2(:) / (2*sigma^2));
    end

    colors = basis \ reshape(target, [], 3);
    raw = reshape(basis * colors, size(target));
    fitted = min(max(raw, 0), 1);
    rmse = sqrt(mean((target(:) - fitted(:)).^2));
    diagnostics.rmse(i) = rmse;
    fprintf('%3d Gaussians: RGB RMSE = %.6f\n', n^2, rmse);
    subplot(1, 3, i + 1);
    image(fitted);
    axis image off
    title(sprintf('%d splats | %.4f', n^2, rmse));
end
end

function rgb = paint(rgb, mask, color)
pixels = reshape(rgb, [], 3);
pixels(mask(:), :) = repmat(color, nnz(mask), 1);
rgb = reshape(pixels, size(rgb));
end
