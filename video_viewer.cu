#include <jetson-utils/videoSource.h>
#include <jetson-utils/videoOutput.h>
#include <jetson-utils/cudaColorspace.h>
#include <jetson-utils/cudaMappedMemory.h>
#include <jetson-utils/imageIO.h>
#include <jetson-utils/cudaResize.h>
#include <cuda_runtime.h>
#include <jetson-utils/cudaFont.h>
#include <jetson-utils/cudaMath.h>

#include <opencv2/highgui.hpp>
#include <opencv2/cudaimgproc.hpp>

#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <chrono>
#include <vector>
#include <cmath>


using namespace std;
const int BLOCK_SIZE_X = 16;
const int BLOCK_SIZE_Y = 16;



//  CUDA Kernel for demo
__global__ void dummyKernel(uchar3* inputFrame, unsigned char* mask, int width, int height) {

	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
    	if (x >= width || y >= height)
        	return;

	int idx = y * width + x;
    
	uchar3& pixel = inputFrame[idx] ;
	
	unsigned char R = pixel.x ;
	unsigned char G = pixel.y ;
	unsigned char B = pixel.z ;
	
	int sum = R + G + B;
	bool isRed = (R>80) && (sum > 0) && (R * 100 > 50 * sum) && (R > G + 40); // Red > 50% of the pixel's color
	unsigned char v = isRed ? 255 : 0;
	mask[idx] = v;
         
}

// ifall neighbours white -> stays white
__global__ void erode(const unsigned char* in, unsigned char* out, int w, int h) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= w || y >= h) return;   // FIXED: was y >= w
	unsigned char m = 255;
	for (int dy = -1; dy <= 1; dy++)
		for (int dx =-1; dx <= 1; dx++) {
			int xx = x + dx, yy = y + dy;
			if (xx < 0 || yy < 0 || xx >= w || yy >= h || in[yy * w + xx] == 0) m = 0;
		}
	out[y*w+x] = m;
}

//if any neighbour is white -> white
__global__ void dilate(const unsigned char* in, unsigned char* out, int w, int h) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= w || y >= h) return;
	unsigned char m = 0;
	for (int dy = -1; dy <= 1; dy++) 
		for (int dx = -1; dx <= 1; dx++) {
			int xx = x + dx, yy = y + dy;
			if (xx >= 0 && yy >= 0 && xx < w && yy < h && in[yy * w + xx] == 255) m = 255;
		}
	
	out[y*w+x] = m;
}


// paint green pixels around the target
__global__ void showMask(uchar3* img, const unsigned char* mask, int w, int h) {
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= w || y >= h) return;
	int idx = y*w+x;
	if (mask[idx] == 255) img[idx] = make_uchar3(0,255,0);
}

struct Candidate { int minx, maxx, miny, maxy; int area; float C; };

std::vector<Candidate> findCircles(const unsigned char* mask, int* labels, int w, int h)
{
	std::vector<Candidate> result;
	std::vector<int> stack;
	for (int i = 0; i < w*h; i++) labels[i] = 0;
	int label = 0;

	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++) {
		int start = y * w + x;
		if (mask[start] != 255 || labels[start] != 0) continue;

		// 1. Floof fill : give the same label to all touching white pixels
		label++;
		Candidate c = { x, x, y, y, 0, 0.0f };
		stack.clear();
		stack.push_back(start);
		labels[start] = label;
		while (!stack.empty()) {
			int p = stack.back(); stack.pop_back();
			int px = p % w, py = p / w;
			c.area++;
			if (px < c.minx) c.minx = px;
			if (px > c.maxx) c.maxx = px;
			if (py < c.miny) c.miny = py;
			if (py > c.maxy) c.maxy = py;
			for (int dy = -1; dy <= 1; dy++)
			for (int dx = -1; dx <= 1; dx++) {
				int nx = px + dx, ny = py + dy;
				if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
				int q = ny * w + nx;
				if (mask[q] == 255 && labels[q] == 0) { labels[q] = label; stack.push_back(q); }
			}
		}

		// 2. Size & shape of the box
		int bw = c.maxx - c.minx + 1;
		int bh = c.maxy - c.miny + 1;
		if (bw < 20 || bh < 20) continue;
		float ratio = (float)bw / bh;
		if (ratio < 0.75f || ratio > 1.33f) continue;

		// 3. Filled area A and outline perimet P, row by row
		float A = 0, P = 0;
		int prevL = -1, prevR = -1;
		for (int yy = c.miny; yy <= c.maxy; yy++) {
			int L = -1, R = -1;
			for (int xx = c.minx; xx <= c.maxx; xx++) {
				if (labels[yy*w+xx] == label) {
					if (L<0) L = xx; 
					R = xx; 
				}
			}
			if (L < 0) continue;
			A += R - L + 1;
			if (prevL < 0){
				P += R - L + 1;
			} else {
				P += sqrtf((float)((L - prevL) * (L - prevL) + 1));
				P += sqrtf((float)((R - prevR) * (R - prevR) + 1));
			}
			prevL = L; prevR = R;
		}
		P += prevR - prevL + 1;

		// 4. Circularity
		c.C = 4.0f * 3.14159f * A / (P * P);
		//if (bw > 40) printf("shape %dx%d C = %.2f  %s\n", bw, bh, c.C, c.C > 0.85f ? "CIRCLE" : "rejected");
		if (c.C > 0.85f) result.push_back(c);
	}
	return result;
}



void drawRect(uchar3* img, int w, int x0, int y0, int x1, int y1, uchar3 color)
{
	for (int x = x0; x <= x1; x++) { img[y0 * w + x] = color; img[y1 * w + x] = color; }
	for (int y = y0; y <= y1; y++) { img[y * w + x0] = color; img[y * w + x1] = color; }	
}


// ============================================================================
// [NEW] LESSON 5 - read the number by template matching (CPU, 32x32 patches)
// ============================================================================
const bool  LEARN_MODE = false;     // true = save patches to make templates, false = read signs
const int   PS = 32;               // patch size: 32 x 32 pixels
const float MIN_SCORE  = 0.50f;    // best match: at least 50 % of the useful ink in common
const float MIN_MARGIN = 0.15f;    // and 0.15 better than the second best
const int   NCLASS = 7;
const int   SPEEDS[NCLASS] = {30, 50, 70, 80, 90, 110, 130};
const int   NVAR = 10;                         // FIXED: up to 10 templates per speed: 50.pgm, 50b.pgm, 50c.pgm
unsigned char templ[NCLASS][NVAR][PS * PS];   // FIXED: the templates (1 = dark ink, 0 = light)
bool          haveTempl[NCLASS][NVAR];        // which template files were found
unsigned char useful[PS * PS];                // 1 = pixel where the templates DIFFER (0 = same in all)

// Call once after loading: keep only the pixels that help to tell the numbers apart.
// Example: the "0" at the right of 30, 50, 70, 80, 90 is the same in all, so it is ignored.
void computeUseful()
{
    for (int i = 0; i < PS * PS; i++) {
        int ink = 0, total = 0;
        for (int k = 0; k < NCLASS; k++)
            for (int v = 0; v < NVAR; v++)
                if (haveTempl[k][v]) { total++; if (templ[k][v][i]) ink++; }
        useful[i] = (ink > 0 && ink < total) ? 1 : 0;   // not all ink, not all white
    }
}


// Cut the number out of the circle and stretch it to fill a 32x32 patch (1 = dark ink)
void makePatch(const uchar3* img, int w, const Candidate& c, unsigned char* patch)
{
    float cx = (c.minx + c.maxx) / 2.0f;              // centre of the sign
    float cy = (c.miny + c.maxy) / 2.0f;
    float r  = 0.33f * (c.maxx - c.minx + 1);         // radius of the white disc, inside the red ring

    // 1. Average brightness inside the white disc -> threshold for "dark ink"
    float mean = 0; int n = 0;
    for (int y = (int)(cy - r); y <= (int)(cy + r); y++)
        for (int x = (int)(cx - r); x <= (int)(cx + r); x++) {
            if ((x - cx) * (x - cx) + (y - cy) * (y - cy) > r * r) continue;
            uchar3 p = img[y * w + x];
            mean += (p.x + p.y + p.z) / 3.0f; n++;
        }
    float thr = 0.7f * mean / n;

    // 2. Box around the ink (the digits) inside the disc
    int x0 = 100000, y0 = 100000, x1 = -1, y1 = -1;
    for (int y = (int)(cy - r); y <= (int)(cy + r); y++)
        for (int x = (int)(cx - r); x <= (int)(cx + r); x++) {
            if ((x - cx) * (x - cx) + (y - cy) * (y - cy) > r * r) continue;
            uchar3 p = img[y * w + x];
            if ((p.x + p.y + p.z) / 3.0f < thr) {
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
        }
    if (x1 < 0) { for (int k = 0; k < PS * PS; k++) patch[k] = 0; return; }   // no ink found

    // 3. Stretch that box to 32x32 (same size whatever the distance of the sign)
    float sx = (x1 - x0 + 1) / (float)PS;
    float sy = (y1 - y0 + 1) / (float)PS;
    for (int j = 0; j < PS; j++)
        for (int i = 0; i < PS; i++) {
            uchar3 p = img[(int)(y0 + (j + 0.5f) * sy) * w + (int)(x0 + (i + 0.5f) * sx)];
            patch[j * PS + i] = ((p.x + p.y + p.z) / 3.0f < thr) ? 1 : 0;
        }
}

// Save a patch as a small PGM image (text format, opens in the image viewer)
bool savePatch(const char* name, const unsigned char* patch)
{
    FILE* f = fopen(name, "w");
    if (!f) return false;
    fprintf(f, "P2\n%d %d\n255\n", PS, PS);
    for (int k = 0; k < PS * PS; k++)
        fprintf(f, "%d%c", patch[k] ? 0 : 255, (k % PS == PS - 1) ? '\n' : ' ');
    fclose(f);
    return true;
}

// Load a PGM template saved by savePatch
bool loadPatch(const char* name, unsigned char* patch)
{
    FILE* f = fopen(name, "r");
    if (!f) return false;
    char magic[3];
    int w, h, maxv;
    if (fscanf(f, "%2s %d %d %d", magic, &w, &h, &maxv) != 4 || w != PS || h != PS) { fclose(f); return false; }
    for (int k = 0; k < PS * PS; k++) {
        int v;
        if (fscanf(f, "%d", &v) != 1) { fclose(f); return false; }
        patch[k] = (v < 128) ? 1 : 0;
    }
    fclose(f);
    return true;
}

// Show a patch in the terminal: # = ink, . = background
void printPatch(const unsigned char* patch)
{
    for (int j = 0; j < PS; j++) {
        for (int i = 0; i < PS; i++) printf("%c", patch[j * PS + i] ? '#' : '.');
        printf("\n");
    }
}

// Compare with every template. Score = common ink / all ink (1 = same digits).
// Each speed keeps the score of its BEST variant. Returns the speed, or -1 = unknown
// FIXED: whole loop rewritten for several templates per speed (v) + "either" counted again
int readNumber(const unsigned char* patch, float* bestScore, float* secondScore)
{
    float best = 0, second = 0;
    int bestK = -1;
    for (int k = 0; k < NCLASS; k++) {
        float s = 0;                                   // best score among the variants of speed k
        bool found = false;
        for (int v = 0; v < NVAR; v++) {
            if (!haveTempl[k][v]) continue;
            found = true;
            int both = 0, either = 0;
            for (int i = 0; i < PS * PS; i++) {
                if (!useful[i]) continue;                   // same in all templates: skip
                if (patch[i] && templ[k][v][i]) both++;     // ink in both
                if (patch[i] || templ[k][v][i]) either++;   // ink in at least one
            }
            float sv = (either > 0) ? both / (float)either : 0;
            if (sv > s) s = sv;
        }
        if (!found) continue;
        if (s > best) { second = best; best = s; bestK = k; }
        else if (s > second) second = s;
    }
    *bestScore = best;
    *secondScore = second;
    if (bestK < 0 || best < MIN_SCORE || best - second < MIN_MARGIN) return -1;   // unknown
    return SPEEDS[bestK];
}


int main(int argc, char** argv) {

	printf("===== final version(read number) =====\n");

// [NEW] lesson 5: load templates/50.pgm, 50b.pgm, 50c.pgm, ...   (FIXED: several per speed)
const char* suffix[NVAR] = {"", "a", "b", "c" ,"d", "e", "f", "g","h", "i"};
int nTempl = 0;
for (int k = 0; k < NCLASS; k++)
    for (int v = 0; v < NVAR; v++) {
        char name[64];
        sprintf(name, "templates/%d%s.pgm", SPEEDS[k], suffix[v]);
        haveTempl[k][v] = loadPatch(name, templ[k][v]);
        if (haveTempl[k][v]) { nTempl++; printf("template %s loaded\n", name); }
    }
computeUseful();   // ignore pixels that are the same in all templates (the common "0")
{ int nu = 0; for (int i = 0; i < PS * PS; i++) nu += useful[i]; printf("useful pixels: %d of %d\n", nu, PS * PS); }
printf("%d templates loaded, LEARN_MODE = %s\n", nTempl, LEARN_MODE ? "ON" : "OFF");
int patchCount = 0;

    // Create input/output streams
    videoSource* input = videoSource::Create(argc, argv, ARG_POSITION(0));
    videoOutput* output = videoOutput::Create(argv[2], argc, argv);

    if (!input)
        return 0;

    // Pointers for various image buffers
    uchar3* imgCur = NULL;          // Current frame in RGB
    uchar3* imgSmall = NULL;        // Downscaled frame in RGB
    
    
    double fpsCount = 0.0;

    // Get input dimensions and calculate output dimensions
    int inputWidth = input->GetWidth();
    int inputHeight = input->GetHeight();
    int outputWidth = inputWidth * 0.5f;
    int outputHeight = inputHeight * 0.5f;

    // Allocate memory for the images using CUDA Mapped Memory
    if (!cudaAllocMapped(&imgSmall, outputWidth, outputHeight))
        return false;

   unsigned char* mask = NULL;
   unsigned char* mask2 = NULL;
   int* labels = (int*)malloc(outputWidth * outputHeight * sizeof(int));
   if (!cudaAllocMapped((void**)&mask, outputWidth * outputHeight)) return 1;
   if (!cudaAllocMapped((void**)&mask2, outputWidth * outputHeight)) return 1;
    
    // Configure the CUDA grid and block dimensions
    dim3 BS(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocks((outputWidth + BS.x - 1) / BS.x, (outputHeight + BS.y - 1) / BS.y);

    // Load a font for overlay text
    cudaFont* font = cudaFont::Create();
    if (!font) {
        LogError("failed to load font for overlay\n");
        return 1;
    }

    char str[256] = "fps = ...";   // FIXED: start value (was empty for 20 frames)
    int frameCount = 0; // Count the number of processed frames

    const int CONFIRM_FRAMES = 5;   // same number this many frames -> confirmed
    int currentSpeed = -1;          // shown value (-1 = "--")
    int candidate    = -1;          // number being checked
    int candCount    = 0;           // how many frames it was read
    int missed       = 0;           // frames without a usable reading
    cudaEvent_t evStart, evGpu;
    cudaEventCreate(&evStart);
    cudaEventCreate(&evGpu);
    const int WARMUP = 30;               // ignore the first 30 frames
    double sumGpu = 0, sumCpu = 0, sumTotal = 0;
    int nMeasured = 0;
    double sumLoop = 0;                                          // whole loop time
    int nLoop = 0;
    auto tPrevLoop = std::chrono::high_resolution_clock::now();

   cudaEvent_t evR, evE;                  // after resize, after erode
   cudaEventCreate(&evR); cudaEventCreate(&evE);
   double sumResize = 0, sumRed = 0, sumMorph = 0;

    // Main processing loop
    while (true) {
        int status = 0;

        // Capture a new frame
        if (!input->Capture(reinterpret_cast<void**>(&imgCur), IMAGE_RGB8, 1000, &status)) {
            if (status == videoSource::TIMEOUT)
                continue; // Continue if there's a timeout
            break;        // Stop on end-of-stream or error
        }

		std::chrono::system_clock::time_point startTime = std::chrono::system_clock::now(); 

	cudaDeviceSynchronize();          // wait for older GPU work (e.g. window drawing) before timing
	cudaEventRecord(evStart);
        auto t0 = std::chrono::high_resolution_clock::now();

        // Downscale the current frame and convert to grayscale
        if (CUDA_FAILED(cudaResize(imgCur, inputWidth, inputHeight, imgSmall, outputWidth, outputHeight)))
            return false;
	cudaEventRecord(evR);

        // kernel call
        dummyKernel<<<blocks, BS>>>(imgSmall, mask, outputWidth, outputHeight);
	erode <<<blocks, BS>>>(mask, mask2, outputWidth, outputHeight);
	cudaEventRecord(evE);
	dilate<<<blocks, BS>>>(mask2, mask, outputWidth, outputHeight);
        cudaDeviceSynchronize();

        // [NEW] lesson 7: GPU time (resize + 3 kernels)
	cudaEventRecord(evGpu);
	cudaEventSynchronize(evGpu);
	float gpuMs = 0;
	cudaEventElapsedTime(&gpuMs, evStart, evGpu);
	auto t1 = std::chrono::high_resolution_clock::now();


	std::vector<Candidate> circles = findCircles(mask, labels, outputWidth, outputHeight);

	// [NEW] lesson 5: read the number inside each circle
	//       (done BEFORE showMask/drawRect, so the image is still clean)
	std::vector<int> readings;
	for (size_t i = 0; i < circles.size(); i++) {
	    unsigned char patch[PS * PS];
	    makePatch(imgSmall, outputWidth, circles[i], patch);

	    if (LEARN_MODE) {
		// one circle, every 30 frames: save it as a possible template
		if (circles.size() == 1 && frameCount % 30 == 0) {
		    char name[64];
		    sprintf(name, "patch_%d.pgm", patchCount++);
		    savePatch(name, patch);
		    printf("saved %s :\n", name, circles[i].maxx - circles[i].minx + 1, circles[i].maxy - circles[i].miny + 1);
		    printPatch(patch);
		}
		readings.push_back(-1);
	    } else {
		float best, second;
		int speed = readNumber(patch, &best, &second);
		//printf("reading: %d   best = %.2f   second = %.2f\n", speed, best, second);
		readings.push_back(speed);
	    }
	}

// [NEW] lesson 6: update the confirmed speed
int frameReading = -1;                              // the reading of THIS frame
if (circles.size() == 1) frameReading = readings[0]; // 0 or 2+ signs: no update
if (frameReading > 0) {
    missed = 0;
    if (frameReading == candidate) candCount++;      // same number again
    else { candidate = frameReading; candCount = 1; } // new number: start again
    if (candCount >= CONFIRM_FRAMES && candidate != currentSpeed) {
        currentSpeed = candidate;
        printf(">>> CONFIRMED: %d km/h (frame %d)\n", currentSpeed, frameCount);
    }
} else if (++missed > 15) {                          // nothing usable for 15 frames
    candidate = -1;
    candCount = 0;
}


// [NEW] tests: logs + saved frames
const bool SAVE_FRAMES = false;              // save 1 clean frame out of 10 into frames/
static FILE* logf = fopen("results.csv", "w");
static FILE* boxf = fopen("boxes.csv", "w");
if (frameCount == 0) {
    if (logf) fprintf(logf, "frame,signs,reading,candidate,count,shown\n");
    if (boxf) fprintf(boxf, "frame,minx,miny,maxx,maxy,reading\n");
}
if (logf) {
    fprintf(logf, "%d,%d,%d,%d,%d,%d\n", frameCount, (int)circles.size(),
            frameReading, candidate, candCount, currentSpeed);
    fflush(logf);
}
if (boxf) {
    for (size_t i = 0; i < circles.size(); i++)
        fprintf(boxf, "%d,%d,%d,%d,%d,%d\n", frameCount, circles[i].minx, circles[i].miny,
                circles[i].maxx, circles[i].maxy, readings[i]);
    fflush(boxf);
}
if (SAVE_FRAMES && frameCount % 10 == 0) {         // clean image, before green and boxes
    char fname[64];
    sprintf(fname, "frames/frame_%04d.jpg", frameCount);
    saveImage(fname, imgSmall, outputWidth, outputHeight);
}

// [NEW] lesson 7: CPU time (circles + reading + confirmation)
auto t2 = std::chrono::high_resolution_clock::now();

// display: green mask (GPU), then yellow boxes + reading (CPU)
showMask<<<blocks, BS>>>(imgSmall, mask, outputWidth, outputHeight);
cudaDeviceSynchronize();
for (size_t i = 0; i < circles.size(); i++) {
    drawRect(imgSmall, outputWidth,
             circles[i].minx, circles[i].miny, circles[i].maxx, circles[i].maxy,
             make_uchar3(255, 255, 0));   // yellow box
    char txt[32];
    if (readings[i] > 0) sprintf(txt, "%d", readings[i]);
    else                 sprintf(txt, "?");
    font->OverlayText(imgSmall, outputWidth, outputHeight, txt,
                      circles[i].minx, circles[i].miny,
                      make_float4(255, 255, 0, 255), make_float4(0, 0, 0, 150));
}
  
  
        frameCount++; // Increment frame count
		std::chrono::system_clock::time_point stopTime = std::chrono::system_clock::now(); 

        // Timekeeping
        if (frameCount % 20 == 0) {			
            fpsCount = (1000.0 / std::chrono::duration_cast<std::chrono::milliseconds>(stopTime - startTime).count());
            sprintf(str, "%s %d", "fps = ", (int)fpsCount);

        }

        // Display FPS overlay text

        font->OverlayText(imgSmall, outputWidth, outputHeight,
                        str, 5, 5 + (font->GetSize() + 5), 
                        make_float4(255,255,255,255), make_float4(0,0,0,100));

	// [NEW] lesson 6: final display, white on black, top-left
	char limitTxt[64];
	if (currentSpeed > 0) sprintf(limitTxt, "Speed limit: %d km/h", currentSpeed);
	else                  sprintf(limitTxt, "Speed limit: --");
	font->OverlayText(imgSmall, outputWidth, outputHeight, limitTxt, 5, 5,
        	make_float4(255, 255, 255, 255), make_float4(0, 0, 0, 255));

	// [NEW] lesson 7: total time + averages (warm-up frames excluded)
	auto t3 = std::chrono::high_resolution_clock::now();
	if (frameCount > WARMUP) {
	    float a = 0, b = 0;
	    cudaEventElapsedTime(&a, evStart, evR); sumResize += a;            // resize
	    cudaEventElapsedTime(&b, evR, evE);     sumRed += b;               // red mask + erode
	    sumMorph += gpuMs - a - b;    
	    double cpuMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
	    double totMs = std::chrono::duration<double, std::milli>(t3 - t0).count();
	    sumGpu += gpuMs; sumCpu += cpuMs; sumTotal += totMs; nMeasured++;
	    if (nMeasured % 30 == 0)
		printf("[time] GPU %.2f ms | CPU %.2f ms | total %.2f ms | %.1f fps  (avg of %d frames)\n",
		       sumGpu / nMeasured, sumCpu / nMeasured, sumTotal / nMeasured,
		       1000.0 / (sumTotal / nMeasured), nMeasured);
	}

        // Render the processed frame to the output window
        if (output != NULL) {
            output->Render(imgSmall, outputWidth, outputHeight);
            if (!output->IsStreaming())  // Stop if the user closes the window
                break;
        }

	// [NEW] lesson 7: overall program frame rate (capture + processing + display)
	auto tNow = std::chrono::high_resolution_clock::now();
	double loopMs = std::chrono::duration<double, std::milli>(tNow - tPrevLoop).count();
	tPrevLoop = tNow;
	if (frameCount > WARMUP) { sumLoop += loopMs; nLoop++; }

    }


    // Cleanup resources
    SAFE_DELETE(input);
    SAFE_DELETE(output);
    cudaFreeHost(imgSmall);
    free(labels);
    cudaFreeHost(mask);
    cudaFreeHost(mask2);

    // [NEW] lesson 7: final summary
	if (nMeasured > 0)
	    printf("[FINAL] %d frames: GPU %.2f ms | CPU %.2f ms | total %.2f ms | %.1f fps\n",
		   nMeasured, sumGpu / nMeasured, sumCpu / nMeasured, sumTotal / nMeasured,
		   1000.0 / (sumTotal / nMeasured));
	if (nLoop > 0)
	    printf("[FINAL] overall program: %.2f ms per frame = %.1f fps\n",
		   sumLoop / nLoop, 1000.0 / (sumLoop / nLoop));
	if (nMeasured > 0)
	    printf("[FINAL] GPU detail: resize %.2f | red+erode %.2f | dilate %.2f ms\n",
		   sumResize / nMeasured, sumRed / nMeasured, sumMorph / nMeasured);
	cudaEventDestroy(evStart);
	cudaEventDestroy(evGpu);

    return 0;
}
