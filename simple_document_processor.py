import re
import asyncio
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor

class SimpleDocumentProcessor:
    """Simple document processing with basic chunking"""
    
    def __init__(self):
        # Chunk settings
        self.chunk_size = 400  # characters
        self.chunk_overlap = 50
        self.min_chunk_size = 50
        
        # Common separators for text splitting
        self.separators = ["\n\n", "\n", ".", "!", "?", ";", ",", " ", ""]
    
    def count_tokens_approx(self, text: str) -> int:
        """Approximate token count (4 chars ≈ 1 token)"""
        return len(text) // 4
    
    def preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for better chunking"""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page breaks and form feeds
        text = re.sub(r'[\f\r]', '\n', text)
        
        # Normalize newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove lines with only special characters
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if len(line) > 3 and not re.match(r'^[^\w]*$', line):
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def split_text_simple(self, text: str) -> List[str]:
        """Simple, efficient text splitting without recursion"""
        
        if len(text) <= self.chunk_size:
            return [text] if len(text) >= self.min_chunk_size else []
        
        chunks = []
        
        # Try each separator in order
        for separator in self.separators:
            if separator in text:
                splits = text.split(separator)
                
                current_chunk = ""
                for split in splits:
                    # Add separator back if not empty
                    if separator and split:
                        split = split + separator
                    
                    # Check if adding this split would exceed chunk size
                    test_chunk = current_chunk + split
                    
                    if len(test_chunk) <= self.chunk_size:
                        current_chunk = test_chunk
                    else:
                        # Save current chunk if it's large enough
                        if len(current_chunk) >= self.min_chunk_size:
                            chunks.append(current_chunk.strip())
                        
                        # Start new chunk with overlap
                        if self.chunk_overlap > 0 and len(current_chunk) > self.chunk_overlap:
                            overlap = current_chunk[-self.chunk_overlap:]
                            current_chunk = overlap + split
                        else:
                            current_chunk = split
                
                # Add final chunk
                if len(current_chunk) >= self.min_chunk_size:
                    chunks.append(current_chunk.strip())
                
                # If we got good chunks, return them
                if chunks:
                    return chunks
        
        # Fallback: split by character count
        return self._split_by_chars(text)
    
    def _split_by_chars(self, text: str) -> List[str]:
        """Split text by character count as fallback"""
        chunks = []
        
        # Ensure we don't create empty chunks
        if len(text) < self.min_chunk_size:
            return []
        
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            if len(chunk) >= self.min_chunk_size:
                chunks.append(chunk)
            
            # Safety check to prevent infinite loops
            if len(chunks) > 1000:  # Reasonable limit
                print(f"⚠️ Too many chunks generated, stopping at {len(chunks)}")
                break
        
        return chunks
    
    async def process_documents(self, documents: List[str]) -> List[Dict[str, Any]]:
        """Process documents into optimized chunks"""
        
        processed_chunks = []
        
        # Use thread executor for CPU-intensive processing
        loop = asyncio.get_event_loop()
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            tasks = []
            
            for doc_id, content in enumerate(documents):
                task = loop.run_in_executor(
                    executor,
                    self._process_single_document,
                    content, doc_id
                )
                tasks.append(task)
            
            # Wait for all documents to be processed
            document_chunks = await asyncio.gather(*tasks)
            
            # Flatten the results
            for chunks in document_chunks:
                processed_chunks.extend(chunks)
        
        print(f"✅ Processed {len(documents)} documents into {len(processed_chunks)} chunks")
        return processed_chunks
    
    def _process_single_document(self, content: str, doc_id: int) -> List[Dict[str, Any]]:
        """Process a single document into chunks"""
        
        try:
            # Preprocess the content
            cleaned_content = self.preprocess_text(content)
            
            if len(cleaned_content.strip()) < self.min_chunk_size:
                return []
            
            # Split into chunks with error handling
            try:
                chunks = self.split_text_simple(cleaned_content)
            except Exception as e:
                print(f"⚠️ Error splitting document {doc_id}: {e}, using simple character splitting")
                chunks = self._split_by_chars(cleaned_content)
            
            processed_chunks = []
            
            for chunk_id, chunk in enumerate(chunks):
                chunk = chunk.strip()
                
                # Skip tiny chunks
                if len(chunk) < self.min_chunk_size:
                    continue
                
                # Extract key information for better search
                try:
                    chunk_info = self._extract_chunk_info(chunk)
                except Exception as e:
                    print(f"⚠️ Error extracting chunk info: {e}")
                    chunk_info = {
                        'has_numbers': False,
                        'has_percentages': False,
                        'has_dates': False,
                        'sentence_count': 1
                    }
                
                processed_chunks.append({
                    'content': chunk,
                    'metadata': {
                        'doc_id': doc_id,
                        'chunk_id': chunk_id,
                        'token_count': self.count_tokens_approx(chunk),
                        'char_count': len(chunk),
                        'has_numbers': chunk_info['has_numbers'],
                        'has_percentages': chunk_info['has_percentages'],
                        'has_dates': chunk_info['has_dates'],
                        'sentence_count': chunk_info['sentence_count']
                    }
                })
                
                # Safety limit to prevent excessive memory usage
                if len(processed_chunks) > 500:
                    print(f"⚠️ Document {doc_id} generated too many chunks, stopping at {len(processed_chunks)}")
                    break
            
            return processed_chunks
            
        except Exception as e:
            print(f"❌ Error processing document {doc_id}: {e}")
            return []
        
        return processed_chunks
    
    def _extract_chunk_info(self, chunk: str) -> Dict[str, Any]:
        """Extract useful information from chunk for metadata"""
        
        # Check for numbers and percentages
        has_numbers = bool(re.search(r'\d+', chunk))
        has_percentages = bool(re.search(r'\d+\s*%', chunk))
        
        # Check for dates
        date_patterns = [
            r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}',  # MM/DD/YYYY or DD/MM/YYYY
            r'\d{4}[/-]\d{1,2}[/-]\d{1,2}',    # YYYY/MM/DD
            r'\b\d{1,2}\s+(months?|years?|days?)\b',  # "2 months", "1 year"
        ]
        has_dates = any(re.search(pattern, chunk, re.IGNORECASE) for pattern in date_patterns)
        
        # Count sentences (approximate)
        sentence_count = len(re.findall(r'[.!?]+', chunk))
        
        return {
            'has_numbers': has_numbers,
            'has_percentages': has_percentages,
            'has_dates': has_dates,
            'sentence_count': max(1, sentence_count)
        }
    
    def prepare_context(self, search_results: List[Dict], max_chars: int = 2000) -> str:
        """Prepare context from search results with character limit"""
        
        if not search_results:
            return "No relevant information found."
        
        context_parts = []
        total_chars = 0
        
        # Sort by similarity (highest first)
        sorted_results = sorted(search_results, key=lambda x: x.get('similarity', 0), reverse=True)
        
        for result in sorted_results:
            content = result['content']
            content_chars = len(content)
            
            # Check if adding this content would exceed character limit
            if total_chars + content_chars > max_chars:
                # Try to fit partial content
                remaining_chars = max_chars - total_chars
                if remaining_chars > 100:  # Only if we have reasonable space left
                    # Truncate content to fit
                    truncated_content = content[:remaining_chars] + "..."
                    context_parts.append(truncated_content)
                break
            
            context_parts.append(content)
            total_chars += content_chars
        
        return "\n\n".join(context_parts)

# Global document processor instance
document_processor = SimpleDocumentProcessor()

# Convenience functions
async def process_documents(documents: List[str]) -> List[Dict]:
    """Process documents into chunks"""
    return await document_processor.process_documents(documents)

def prepare_context(search_results: List[Dict], max_chars: int = 2000) -> str:
    """Prepare context from search results"""
    return document_processor.prepare_context(search_results, max_chars)
