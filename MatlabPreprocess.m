% image read 
img = imread("handwritten_digits\eight_edge.jpeg");
img = im2gray(img);
img = im2double(img);

img = imresize(img, min(1, 512/max(size(img))));

ink = max(imgaussfilt(img, 20) - img, 0); % 2D bell curve/ gaussian filter weighted centered on pixel
mask = bwareafilt(imbinarize(ink), 1); % binary white area filter requires logical (0/1) data
[r, c] = find(mask);
digit = double(mask(min(r):max(r), min(c) : max(c)));
target_size = max(1, round(20 * size(digit)/ max(size(digit))));
digit = imresize(digit, target_size, "bilinear");

canvas = zeros(28, 28);
offset = floor((28 - target_size)/2);
canvas(offset(1) + (1:target_size(1)), offset(2) + (1:target_size(2))) = digit;

imshow(canvas);

writematrix(reshape(canvas.', [], 1), "matlab_generated_inputs/eight_edge.csv");
imwrite(canvas, "matlab_output_images\eight_edge_28x28.png");



