//! Measure existing Huffman IGDs without decoding pixels or writing image files.
use gdcompress::{EncodedData, IgdFile};
use std::io::{self, BufRead, Write};

fn measure(bytes: Vec<u8>) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let file_bytes = bytes.len();
    if file_bytes < 32 || u64::from_le_bytes(bytes[24..32].try_into()?) != (file_bytes - 32) as u64
    {
        return Err("Invalid IGD payload length".into());
    }
    let data = IgdFile::from_bytes(bytes).to_compressed_data()?;
    let EncodedData::Huffman(huffman) = &data.encoded_data else {
        return Err(
            "ML storage accounting requires Huffman encoding: normal/RLE mix IDs and deviations"
                .into(),
        );
    };
    // The serializer stores this stream in its own byte-aligned section.
    // Keep every other byte, including metadata, padding, codebook and offsets.
    let deviation_bits = huffman.raw_deviation_bit_stream().len();
    if deviation_bits
        != huffman
            .get_num_samples()
            .checked_mul(huffman.get_num_deviation_bits())
            .ok_or("Deviation length overflow")?
    {
        return Err("Inconsistent deviation stream length".into());
    }
    let deviation_bytes = deviation_bits.div_ceil(8);
    if deviation_bytes > file_bytes {
        return Err("Deviation section exceeds IGD length".into());
    }
    Ok((file_bytes, deviation_bytes))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let path = line?;
        let result = std::fs::read(&path).map_err(Into::into).and_then(measure);
        match result {
            Ok((full, deviations)) => writeln!(output, "{full}\t{deviations}")?,
            Err(error) => writeln!(
                output,
                "ERROR\t{}",
                error.to_string().replace(['\n', '\r', '\t'], " ")
            )?,
        }
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdcompress::prelude::*;
    use image::{DynamicImage, Rgb, RgbImage};

    #[test]
    fn counts_serialized_deviation_bytes_including_partial_byte_padding() {
        let image = RgbImage::from_fn(3, 1, |x, _| Rgb([x as u8, 0, 0]));
        let data = BuildImageBitDataSet {
            color_model: ImageColorModel::Rgb,
            pixel_grouping: PixelGrouping::new(1, 1),
            grouping_transform: ImageGroupingTransform::Raw,
            pad_rows_to_word: false,
            ..Default::default()
        }
        .process(DynamicImage::ImageRgb8(image))
        .unwrap();
        let scored = Entropy.process(data.clone()).unwrap();
        let constants = scored.constant_bit_polarity;
        let mut bits = gdcompress::compression::base_bits::BaseBitGroups::new(
            data.num_rows(),
            data.chunk_size(),
        );
        bits.add_constant_bit_positions(&constants.constant_zero_bit_positions);
        bits.add_constant_bit_positions(&constants.constant_one_bit_positions);
        let selected = gdcompress::BaseSelectionContext::new(data, Box::new(bits), constants);
        let pre = BuildSortedBaseTable {}.process(selected).unwrap();
        let normal = EncodeData {}.process(pre.clone()).unwrap();
        let normal_bytes = IgdFile::from_compressed_data(normal)
            .unwrap()
            .as_bytes()
            .to_vec();
        assert!(
            measure(normal_bytes)
                .unwrap_err()
                .to_string()
                .contains("requires Huffman")
        );
        let compressed = EncodeDataHuffman {}.process(pre).unwrap();
        let EncodedData::Huffman(huff) = &compressed.encoded_data else {
            unreachable!()
        };
        assert_ne!(huff.raw_deviation_bit_stream().len() % 8, 0);
        let expected = huff.raw_deviation_bit_stream().len().div_ceil(8);
        assert!(expected > 0);
        let bytes = IgdFile::from_compressed_data(compressed)
            .unwrap()
            .as_bytes()
            .to_vec();
        assert_eq!(measure(bytes.clone()).unwrap(), (bytes.len(), expected));
        let mut truncated = bytes;
        truncated.pop();
        assert!(measure(truncated).is_err());
    }

    #[test]
    fn constant_image_has_no_deviation_bytes_to_remove() {
        let pixels = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([0, 0, 0])));
        let pipeline = BuildImageBitDataSet {
            pixel_grouping: PixelGrouping::new(1, 1),
            ..Default::default()
        }
        .then(Entropy {})
        .then(SelectBasesAdaptive {
            width_decay: 0.45,
            patience: 5,
            base_bit_impl: BaseBitImpl::Naive,
        })
        .then(BuildSortedBaseTable {})
        .then(EncodeDataHuffman {});
        let bytes = IgdFile::from_compressed_data(pipeline.process(pixels).unwrap())
            .unwrap()
            .as_bytes()
            .to_vec();
        assert_eq!(measure(bytes).unwrap().1, 0);
    }
}
