% read image
img = imread("handwritten_digits\six.jpeg");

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

threshold = bg_mean + 4.5*bg_std;
img(img<threshold)=0;

if (max(img(:)) >0)
    img = img / max(img(:));
end

[rows, cols] = find(img>0);
img = img(min(rows): max(rows), min(cols): max(cols));

[h, w] = size(img);
side = max(h, w);
sq = zeros(side, side);
r_off = floor((side-h)/2) + 1;
c_off = floor((side-w)/2) + 1;
sq(r_off:r_off+h-1, c_off:c_off+w-1) = img;

digit_20x20 = imresize(sq, [20, 20], 'bilinear');

canvas = zeros(28, 28);
canvas(5:24, 5:24) = digit_20x20;


[r_cord, c_cord] = ndgrid(1:28, 1:28);
mass = sum(canvas(:));
r_com = sum (r_cord(:) .* canvas(:))/ mass;
c_com = sum (c_cord(:) .* canvas(:))/ mass;

canvas = circshift(canvas, [round(14.5 - r_com), round(14.5 - c_com)]);


% Showing output image
imagesc(canvas);
colormap("gray");
axis image;
title("Output: Processed Image");
imwrite(canvas, "matlab_output_images\six_28x28.png");

image_T = canvas';
writematrix(image_T(:), "matlab_generated_inputs/six.csv");

