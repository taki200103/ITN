import copy

from transformers.configuration_utils import PretrainedConfig
from transformers import BertConfig

class DecoderInvertTextNormalizationConfig(BertConfig):
    # setting lại pad , eos , bos token và kế thừa lại hểt toàn bộ tham số khác 
    def __init__(self, pad_token_id=1, bos_token_id=0, eos_token_id=2, **kwargs):
        super().__init__(pad_token_id=pad_token_id, bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)
        self.num_hidden_layers = 2 # chỉ cần 2 transformer block thay vì 12 như ban đầu 


class InvertTextNormalizationConfig(PretrainedConfig): # kế thừa từ lớp base cho tất cả cấu hình transformer 
    is_composition = True # đánh dấu mô hình 

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Chỉ khởi tạo encoder và decoder nếu chúng được cung cấp trong kwargs
        if "encoder" in kwargs and "decoder" in kwargs:
            # lấy config và model về 
            encoder_config = kwargs.pop("encoder")
            encoder_model_type = encoder_config.pop("model_type")
            decoder_config = kwargs.pop("decoder")
            decoder_model_type = decoder_config.pop("model_type")

            from transformers.models.auto.configuration_auto import AutoConfig

            # tự config lại encoder và decoder 
            self.encoder = AutoConfig.for_model(encoder_model_type, **encoder_config)
            self.decoder = AutoConfig.for_model(decoder_model_type, **decoder_config)
            self.is_encoder_decoder = True
        else:
            # Nếu không có encoder và decoder, tạo config mặc định
            from transformers.models.auto.configuration_auto import AutoConfig
            encoder_config = BertConfig()
            decoder_config = DecoderInvertTextNormalizationConfig()
            
            self.encoder = encoder_config
            self.decoder = decoder_config
            self.is_encoder_decoder = True

    @classmethod
    def from_encoder_decoder_configs( # cls tham chiếu đến class chứa method đó 
        cls, encoder_config: PretrainedConfig, decoder_config: PretrainedConfig, **kwargs
    ) -> PretrainedConfig:
        r"""
        Khởi tạo một :class:`~transformers.EncoderDecoderConfig` (hoặc lớp kế thừa) 
        từ cấu hình mô hình encoder và cấu hình mô hình decoder đã huấn luyện trước.

        Trả về:
            :class:`EncoderDecoderConfig`: Một thể hiện của đối tượng cấu hình
        """
        decoder_config.is_decoder = True
        decoder_config.add_cross_attention = True # thư viện hugging face thêm lớp crossattention cho decoder do ban đầu thì 
        # pho bert là encoder thôi 

        return cls(encoder=encoder_config.to_dict(), decoder=decoder_config.to_dict(), **kwargs)

    def to_dict(self):
        """
        Tuần tự hóa thể hiện này thành một dictionary Python.
        Ghi đè phương thức `to_dict()` mặc định từ `PretrainedConfig`.

        Trả về:
            :obj:`Dict[str, any]`: Dictionary chứa tất cả các thuộc tính của cấu hình này
        """
        output = copy.deepcopy(self.__dict__)
        output["encoder"] = self.encoder.to_dict()
        output["decoder"] = self.decoder.to_dict()
        output["model_type"] = self.__class__.model_type
        return output
