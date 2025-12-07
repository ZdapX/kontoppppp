
import { GoogleGenAI } from "@google/genai";

// Store keys in memory
let keyPool: string[] = [];

/**
 * Initialize the Gemini service with a list of keys.
 * It automatically adds the process.env.API_KEY as a backup.
 */
export const initializeGemini = (keys: string[]) => {
  const envKey = process.env.API_KEY;
  
  // Create a Set to ensure uniqueness, filter out empty strings
  const validKeys = new Set(
    [...keys, envKey].filter(k => k && typeof k === 'string' && k.trim().length > 0)
  );

  keyPool = Array.from(validKeys);
  console.log(`[CentralGPT] Neural Link Initialized. Active Keys: ${keyPool.length}`);
};

/**
 * Generates content using the Gemini API with automatic key rotation on 429 errors.
 */
export const generateResponse = async (
  prompt: string, 
  systemInstruction: string, 
  base64Image?: string
): Promise<string> => {
  
  // Fail-safe: If pool is empty, try to grab env key again
  if (keyPool.length === 0 && process.env.API_KEY) {
    keyPool.push(process.env.API_KEY);
  }

  if (keyPool.length === 0) {
    return "SYSTEM ERROR: No Neural Links (API Keys) detected. Please configure keys in Admin Panel.";
  }

  // Shuffle keys slightly to distribute load (simple load balancing)
  const shuffledKeys = [...keyPool].sort(() => Math.random() - 0.5);
  
  let lastError: Error | null = null;

  // Attempt generation with each key until one works
  for (const apiKey of shuffledKeys) {
    try {
      const ai = new GoogleGenAI({ apiKey });
      
      // Use 'gemini-2.5-flash' for speed and multimodal support
      const modelId = 'gemini-2.5-flash';

      const parts: any[] = [];
      
      // Handle Image Input
      if (base64Image) {
        // Data URL format: "data:image/png;base64,....."
        // We need to extract the mimeType and the base64 data
        const matches = base64Image.match(/^data:(.+);base64,(.+)$/);
        
        if (matches && matches.length === 3) {
            parts.push({
                inlineData: {
                    mimeType: matches[1],
                    data: matches[2]
                }
            });
        } else {
            console.warn("[CentralGPT] Invalid image format detected. Skipping image attachment.");
        }
      }

      // Add text prompt
      parts.push({ text: prompt });

      const response = await ai.models.generateContent({
        model: modelId,
        contents: {
           role: 'user',
           parts: parts
        },
        config: {
          systemInstruction: systemInstruction,
          temperature: 0.9, // High creativity for the persona
          topK: 40,
        }
      });

      // Valid response received
      if (response.text) {
        return response.text;
      } else {
        throw new Error("Empty response received from node.");
      }

    } catch (error: any) {
      console.warn(`[CentralGPT] Key ending in ...${apiKey.slice(-4)} failed.`);
      lastError = error;

      // Check for specific error codes
      const isRateLimit = error.message?.includes('429') || error.status === 429;
      const isQuota = error.message?.includes('quota') || error.message?.includes('exhausted');

      if (isRateLimit || isQuota) {
        console.log(`[CentralGPT] Rate limit hit. Rerouting neural pathway... (Rotating Key)`);
        continue; // Try next key in loop
      }

      // If it's a different error (e.g., 400 Bad Request), it might be the prompt itself, 
      // but we try one more key just to be safe, unless it's the last one.
      if (shuffledKeys.indexOf(apiKey) === shuffledKeys.length - 1) {
          break;
      }
    }
  }

  // If we exit the loop, all keys failed
  console.error("[CentralGPT] All keys exhausted.", lastError);
  return `SYSTEM FAILURE: All neural pathways severed. (Rate Limit Exceeded on all ${keyPool.length} keys). Error: ${lastError?.message || 'Unknown'}`;
};
