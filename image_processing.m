% read image
img = imread("handwritten_digits\one.jpeg");

% convert to grayscale
img = im2gray(img);

% scale to [0, 1]
img = im2double(img);

% invert polarity
img = 1.0 - img;

[H, W] = size(img);
% [4032, 3024] :: 4:3

r_lines = round(linspace(1, H+1, 4));
c_lines = round(linspace(1, W+1, 4));

outer_pixels = [];
for r = 1:3 
    for c = 1:3
        if ((r==2) & (c==2))
            continue;
        end

        r_start = r_lines(r);
        r_end = r_lines(r+1) - 1;
        c_start = c_lines(c);
        c_end = c_lines(c+1) - 1;

        block = img(r_start:r_end, c_start:c_end);
        outer_pixels = [outer_pixels; block(:)]; 

    end
end

bg_mean = mean(outer_pixels(:));
bg_std = std(outer_pixels(:));

threshold = bg_mean + bg_std;
img(img<threshold)=0;

if (max(img(:)) >0)
    img = img / max(img(:));
end

img = imresize(img, [28, 28], 'bilinear');

imagesc(img);
colormap("gray");
axis image;
title("Output: Processed Image");
imwrite(img, "matlab_output_images\one_28x28.png");

image_T = img';
writematrix(image_T(:), "matlab_generated_inputs/one.csv");



[r_cord, c_cord] = ndgrid(1:28, 1:28);
mass = sum(canvas(:));
r_com = sum (r_cord(:) .* canvas(:))/ mass;
c_com = sum (c_cord(:) .* canvas(:))/ mass;

canvas = circshift(canvas, [round(14.5 - r_com), round(14.5 - c_com)]);
