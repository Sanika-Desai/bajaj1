import google.generativeai as genai
import together
import asyncio
import time
from typing import Optional
from cache_system import cache, CircuitBreaker
import os
from dotenv import load_dotenv

load_dotenv()

# Configure APIs
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
together.api_key = os.getenv("TOGETHER_API_KEY")

# Circuit breakers for each service
gemini_breaker = CircuitBreaker(failure_threshold=3, timeout=30)
together_breaker = CircuitBreaker(failure_threshold=3, timeout=60)

class LLMService:
    """Optimized LLM service with multiple providers and fallbacks"""
    
    def __init__(self):
        # Gemini 2.0 Flash Lite configuration for maximum speed
        self.gemini_config = {
            "temperature": 0.1,
            "top_p": 0.8,
            "top_k": 20,
            "max_output_tokens": 200,  # Keep responses concise for speed
            "response_mime_type": "text/plain",
        }
        
        self.gemini_model = genai.GenerativeModel(
            model_name="gemini-2.0-flash-lite",
            generation_config=self.gemini_config,
        )
        
        # Together.ai configuration as fallback
        self.together_config = {
            "model": "meta-llama/Llama-2-7b-chat-hf",
            "max_tokens": 150,
            "temperature": 0.1,
            "stop": ["Q:", "\n\n"]
        }
    
    async def generate_response(self, query: str, context: str) -> str:
        """Generate response with primary and fallback LLMs"""
        
        # Create optimized prompt
        prompt = self._create_optimized_prompt(query, context)
        
        try:
            # Try Gemini first (primary)
            response = await gemini_breaker.call(
                self._generate_with_gemini, 
                prompt
            )
            return response.strip()
            
        except Exception as e:
            print(f"❌ Gemini error: {str(e)}, falling back to Together.ai")
            
            try:
                # Fallback to Together.ai
                response = await together_breaker.call(
                    self._generate_with_together, 
                    query, 
                    context
                )
                return response.strip()
                
            except Exception as e2:
                print(f"❌ Together.ai error: {str(e2)}")
                return "I apologize, but I'm unable to generate a response at the moment due to service issues."
    
    def _create_optimized_prompt(self, query: str, context: str) -> str:
        """Create optimized prompt for insurance policy Q&A"""
        return f"""You are an expert insurance policy analyst. Based on the provided policy document context, answer the question accurately and concisely.

Context from Policy Document:
{context}

Question: {query}

Instructions:
- Provide a direct, factual answer based only on the policy document
- Include specific details like time periods, percentages, amounts when mentioned
- If the information is not in the context, state "Information not available in the provided document"
- Keep the answer concise but complete
- Use the exact terminology from the policy document

Answer:"""
    
    async def _generate_with_gemini(self, prompt: str) -> str:
        """Generate response using Gemini 2.0 Flash Lite"""
        response = await self.gemini_model.generate_content_async(prompt)
        return response.text
    
    async def _generate_with_together(self, query: str, context: str) -> str:
        """Generate response using Together.ai as fallback"""
        prompt = f"Context: {context}\n\nQ: {query}\nA:"
        
        response = together.Complete.create(
            prompt=prompt,
            **self.together_config
        )
        
        return response['output']['choices'][0]['text']
    
    async def generate_answer_with_context(self, question: str, context: str) -> str:
        """Main interface for generating answers with context"""
        
        # Check cache first
        cache_key = f"{question}||{context[:100]}"  # Use first 100 chars of context for key
        cached_result = cache.get_cached_query(cache_key)
        
        if cached_result and 'answer' in cached_result:
            return cached_result['answer']
        
        # Generate new answer
        start_time = time.time()
        answer = await self.generate_response(question, context)
        response_time = (time.time() - start_time) * 1000
        
        # Cache the result
        cache.cache_query_result(cache_key, {
            'answer': answer,
            'response_time_ms': response_time
        })
        
        return answer

# Global LLM service instance
llm_service = LLMService()

# Convenience functions
async def generate_response(query: str, context: str) -> str:
    """Generate response with context"""
    return await llm_service.generate_response(query, context)

async def generate_answer_with_context(question: str, context: str) -> str:
    """Generate answer with context and caching"""
    return await llm_service.generate_answer_with_context(question, context)
